#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 180 KB 硬预算下按能量选块，并模拟截断+量化，最终测真实 AP。

这是 2.1.33 之后决定路线的那次实验（研究者 2026-11-29 批准先测「硬做」）。

每个策略要回答的只有一句话：
    在 180,000 字节的硬约束下，按块内能量从高到低装，装到满为止，
    被装的块还要经历「τ 截断 + INT8 量化 + 接收端反量化」，
    冻结 V2XViT 在这种输入下的 AP@0.3/0.5/0.7 是多少。

与历史锚点的可比性（关键）：
    历史曲线 `l2:<r>` 的定义是「按块内特征平均绝对值取前 r」，
    本脚本的策略同样是**按能量降序**，因此两者口径一致，可以直接对着
    「18.7%→12.38 / 22.9%→24.95 / 31.4%→35.21」比较。

用法：
    python eval_budget.py --frames 150 --cells 24 --taus 0,0.15,0.2,0.3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
from opencood.utils import eval_utils                             # noqa: E402
import v2xvit_blockmask_v2 as BM                                  # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        j = self.idxs[i]
        return j, self.ds[j]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def expand_keep(keep, cells, H, W):
    """块级 (L,nb_h,nb_w) bool → 像素级 (1,L,H,W) bool，供 set_blocks 用。"""
    k = torch.from_numpy(keep)
    k = k.repeat_interleave(cells, dim=1).repeat_interleave(cells, dim=2)
    return k[:, :H, :W].unsqueeze(0)


def build_budget_keep(feat, cells, tau, budget):
    """按块内能量降序装到 budget 字节，返回 (keep(L,nb_h,nb_w) bool, 统计)。"""
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    cand = []          # (energy, bytes, l, bh, bw)
    for l in range(L):
        if l == 0:
            continue                    # ego 本地不传
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                nb = BM.block_bytes(blk, tau=tau)
                e = float(blk.abs().mean())
                cand.append((e, nb, l, bh, bw))
    cand.sort(key=lambda t: -t[0])      # 能量降序
    used, keep = 0, np.zeros((L, nb_h, nb_w), dtype=bool)
    keep[0, :, :] = True          # ego 本地块永远保留，不传、不计字节
    n_take = 0
    for e, nb, l, bh, bw in cand:
        if used + nb > budget:
            continue                     # 装不下就跳过，继续找更小的
        used += nb
        keep[l, bh, bw] = True
        n_take += 1
    n_remote = sum(1 for c in cand)       # 远端块总数
    return keep, {"take": n_take, "remote": n_remote,
                  "pct": round(n_take / max(1, n_remote) * 100, 2),
                  "used_bytes": int(used),
                  "median_bytes": int(np.median([c[1] for c in cand])) if cand else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--stride", type=int, default=8, help=">0 时等间隔抽帧")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--taus", default="0,0.15,0.2,0.3")
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="/root/ckpt/eval_budget.json")
    args = ap.parse_args()

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    policies = ["full"] + [f"budget:tau{t}" for t in taus]

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.val
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"权重：缺失 {len(miss)}，多余 {len(unexp)}", flush=True)

    BM.install()

    total = len(ds)
    idxs = list(range(0, total, args.stride)) if args.stride > 0 else list(range(total))
    if args.frames > 0:
        idxs = idxs[:args.frames]
    print(f"数据集 {total} 帧，本次 {len(idxs)} 帧，块 {args.cells} 格，"
          f"预算 {args.budget} B，τ={taus}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in policies}
    kept = {p: [0, 0, 0] for p in policies}   # [保留块数, 远端块数, 已用字节]

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        prefetch_factor=2 if args.workers else None,
                        persistent_workers=bool(args.workers),
                        collate_fn=lambda b: b[0])

    def run(batch, keep=None, tau=None):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            BM.set_quant(tau=tau, bits=8, cells=args.cells)
            BM.set_blocks(expand_keep(keep, args.cells, Hf, Wf).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    def record(pol, res):
        gtf = res[4] if len(res) >= 5 else res[3]
        for th in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[pol], th)

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)

            res_full = run(batch)
            feat = BM.last_feat()
            if feat is None:
                continue
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()   # (L,H,W,C)

            if "full" in policies:
                record("full", res_full)
                L, H, W, _ = x.shape
                nbh = (H + args.cells - 1) // args.cells
                nbw = (W + args.cells - 1) // args.cells
                nrem = (L - 1) * nbh * nbw
                kept["full"][0] += nrem
                kept["full"][1] += nrem

            for tau in taus:
                pol = f"budget:tau{tau}"
                keep, info = build_budget_keep(x, args.cells, tau, args.budget)
                kept[pol][0] += info["take"]
                kept[pol][1] += info["remote"]
                kept[pol][2] += info["used_bytes"]
                res = run(batch, keep=keep, tau=tau)
                record(pol, res)

            if (step + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)}  {el/(step+1):.2f}s/帧"
                      f"（{len(policies)} 策略）剩余约 {(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟",
                      flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，用时 {el:.0f}s（{el/len(idxs):.2f}s/帧）", flush=True)

    report = {}
    for p in policies:
        sp = f"/root/ckpt/evalbud_{p.replace(':', '_')}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        take, remote, used = kept[p]
        pct = take / max(1, remote) * 100
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "keep_blocks": take, "remote_blocks": remote,
                     "keep_pct": round(pct, 2),
                     "avg_bytes_per_frame": int(used / max(1, len(idxs)))}
        print(f"  {p:20s} AP30/50/70 = {a}   保留 {pct:5.1f}% "
              f"({take}/{remote})  平均 {used/max(1,len(idxs)):.0f} B/帧", flush=True)

    anchors = [(18.7, 12.38), (22.9, 24.95), (31.4, 35.21), (40.0, 41.36), (100.0, 37.82)]
    print("\n历史锚点（l2 口径，同口径可比）：")
    for r, a in anchors:
        print(f"  保留 {r:5.1f}% → AP@0.5 = {a:5.2f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "elapsed_s": round(el, 1),
                   "cells": args.cells, "budget": args.budget, "taus": taus,
                   "results": report, "anchors": anchors},
                  fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
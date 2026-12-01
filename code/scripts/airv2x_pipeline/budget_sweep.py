#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.3：预算扫描（率—精度前沿）+ 自车下限

口径（本轮固定，不再变）：
  - 帧集：数据集 1223 帧全量、stride 8、前 136 帧（索引 0,8,...,1080），
    并把这 136 个时间戳 ID 落盘，后续所有实验按这份 ID 复现。
  - 块：24 格 = 19.2 m；头 8 B（4 B 索引 + 4 B amax）；ego 不传不量化。
  - 选块：能量降序「装不下就停」（2.2.1 已证明填充块无益）。
  - 预算：每帧 B ∈ {45, 90, 180, 360, 720} KB，τ ∈ {0, 0.1}。
  - 外加「只发自车」作为归一化下限 G(B) 的基准。

用法：python budget_sweep.py --frames 136 --stride 8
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
import v2xvit_blockmask_v3 as BM                                  # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.idxs[i], self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def expand_keep(keep, cells, H, W):
    k = torch.from_numpy(keep)
    k = k.repeat_interleave(cells, dim=1).repeat_interleave(cells, dim=2)
    return k[:, :H, :W].unsqueeze(0)


def stop_select(feat, cells, tau, budget, header_bytes=8):
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    cand = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                cand.append((float(blk.abs().mean()),
                             BM.block_bytes(blk, tau=tau, header_bytes=header_bytes),
                             l, bh, bw))
    cand.sort(key=lambda t: -t[0])
    keep = np.zeros((L, nb_h, nb_w), dtype=bool)
    keep[0, :, :] = True
    used = n = 0
    for e, nb, l, bh, bw in cand:
        if used + nb > budget:
            break
        used += nb
        keep[l, bh, bw] = True
        n += 1
    return keep, {"take": n, "used": int(used), "waste": int(budget - used),
                  "n_cand": len(cand)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="46080,92160,184320,368640,737280")
    ap.add_argument("--taus", default="0,0.1")
    ap.add_argument("--out", default="/root/ckpt/budget_sweep.json")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    pols = ["ego_only"]
    for tau in taus:
        for b in budgets:
            pols.append(f"tau{tau}_B{b//1024}K")

    cfg = yu.load_yaml("/root/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/root/airv2x/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/root/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    total = len(ds)
    idxs = list(range(0, total, args.stride))[:args.frames]
    print(f"数据集 {total} 帧，本次 {len(idxs)} 帧，预算 {[(b//1024) for b in budgets]} KB，τ={taus}",
          flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    agg = {p: [] for p in pols}
    frame_ids = []

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, keep=None, tau=None):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            if tau is not None:
                BM.set_quant(tau=tau, bits=8, cells=args.cells)
            BM.set_blocks(expand_keep(keep, args.cells, Hf, Wf).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            frame_ids.append(str(batch["ego"]["sample_idx"][0]) if "sample_idx" in batch["ego"] else f"idx{idx}")

            # 只发自车：全部远端块都置 0 掩码
            run(batch)                      # 先跑一次拿到特征尺寸
            feat = BM.last_feat()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells
            keep_ego = np.zeros((L, nb_h, nb_w), dtype=bool)
            keep_ego[0, :, :] = True
            res = run(batch, keep=keep_ego, tau=None)
            gtf = res[4] if len(res) >= 5 else res[3]
            for th in (0.3, 0.5, 0.7):
                eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats["ego_only"], th)
            agg["ego_only"].append({"take": 0, "used": 0, "waste": 0})

            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            for tau in taus:
                for b in budgets:
                    keep, info = stop_select(x, args.cells, tau, b)
                    res = run(batch, keep=keep, tau=tau)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"tau{tau}_B{b//1024}K"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    agg[p].append(info)

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/b_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = agg[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks_per_frame": round(float(np.mean([i["take"] for i in it])), 1),
                     "used_bytes": int(np.mean([i["used"] for i in it])),
                     "waste_bytes": int(np.mean([i["waste"] for i in it]))}
        print(f"  {p:14s} AP30/50/70={a} 块/帧={report[p]['blocks_per_frame']:5.1f} "
              f"用{report[p]['used_bytes']:7d}B 废{report[p]['waste_bytes']:6d}B", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "idx_list": idxs, "elapsed_s": round(el, 1),
                   "cells": args.cells, "budgets": budgets, "taus": taus,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
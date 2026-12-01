#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.1：全集复测（τ=0 与 τ=0.1 两个工作点 + 全传），含逐帧字节与可做 bootstrap 的原始计数

相对 2.1.34 的 eval_budget.py 的改动：
  - 用 v3 注入（ego 不量化、块头 8 B 含 amax）
  - 记逐帧最大字节（证明逐帧 ≤ 预算，而不是只看均值）
  - 把每策略每阈值的 tp/fp/score 原始数组存成 npz，供事后配对 bootstrap
"""
import argparse
import json
import os
import pickle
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


def build_budget_keep(feat, cells, tau, budget, header_bytes=8):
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
    used, keep = 0, np.zeros((L, nb_h, nb_w), dtype=bool)
    keep[0, :, :] = True
    n_take = 0
    for e, nb, l, bh, bw in cand:
        if used + nb > budget:
            continue
        used += nb
        keep[l, bh, bw] = True
        n_take += 1
    return keep, {"take": n_take, "remote": len(cand), "used_bytes": int(used)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--frames", type=int, default=0, help="0 = 全部")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--taus", default="0,0.1,0.15")
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="/root/ckpt/fullset.json")
    ap.add_argument("--pickle", default="/root/ckpt/fullset_tpfp.pkl")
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
    print(f"数据集 {total} 帧，本次 {len(idxs)} 帧，τ={taus}，预算 {args.budget} B", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in policies}
    kept = {p: {"take": 0, "remote": 0, "bytes": 0, "max_bytes": 0, "over": 0} for p in policies}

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

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)

            res_full = run(batch)
            feat = BM.last_feat()
            if feat is None:
                continue
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()

            if "full" in policies:
                gtf = res_full[4] if len(res_full) >= 5 else res_full[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res_full[0], res_full[1], gtf, stats["full"], th)

            for tau in taus:
                pol = f"budget:tau{tau}"
                keep, info = build_budget_keep(x, args.cells, tau, args.budget)
                res = run(batch, keep=keep, tau=tau)
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[pol], th)
                kept[pol]["take"] += info["take"]
                kept[pol]["remote"] += info["remote"]
                kept[pol]["bytes"] += info["used_bytes"]
                kept[pol]["max_bytes"] = max(kept[pol]["max_bytes"], info["used_bytes"])
                if info["used_bytes"] > args.budget:
                    kept[pol]["over"] += 1

            if (step + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)}  {el/(step+1):.2f}s/帧  剩余约 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，用时 {el:.0f}s（{el/len(idxs):.2f}s/帧）", flush=True)

    report = {}
    for p in policies:
        sp = f"/root/ckpt/full_{p.replace(':', '_')}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        k = kept[p]
        n = max(1, len(idxs))
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "keep_pct": round(k["take"] / max(1, k["remote"]) * 100, 2),
                     "avg_bytes_per_frame": int(k["bytes"] / n),
                     "max_bytes_per_frame": int(k["max_bytes"]),
                     "over_budget_frames": int(k["over"])}
        print(f"  {p:18s} AP30/50/70={a} 保留{k['take']/max(1,k['remote'])*100:5.2f}% "
              f"均{k['bytes']/n:9.0f}B 最大{k['max_bytes']:8d}B 超预算{k['over']}帧", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "elapsed_s": round(el, 1), "cells": args.cells,
                   "budget": args.budget, "header_bytes": 8, "taus": taus,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "stats": stats}, fh)
    print(f"\n结果: {args.out}\n原始计数: {args.pickle}")


if __name__ == "__main__":
    main()
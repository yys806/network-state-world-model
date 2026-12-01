#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.2：能量前缀深度曲线（不量化、不限字节）

2.2.1 已判定：填充块无益，AP 由「能量排名能装到多深」决定。
本脚本直接测：每帧按能量取前 k 个远端块（k 绝对块数），不量化、不设字节上限，
得到 AP 随前缀深度的曲线，并把每个 k 对应的实际字节数记下来 —— 这条曲线就是
「预算 → AP」的上界包络，后面任何编码方案都是往它上面靠。

顺带核对：top-k 里有多少块是全零块（解释 2.2.1 里 skip 与 stop 完全相同）。

用法：python prefix_curve.py --frames 136 --stride 8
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


def rank_blocks(feat, cells):
    """返回按能量降序的 [(energy, bytes_tau0, l, bh, bw)] 与块网格尺寸。"""
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    out = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                out.append((float(blk.abs().mean()),
                            BM.block_bytes(blk, tau=0.0, header_bytes=8),
                            float(blk.abs().max()), l, bh, bw))
    out.sort(key=lambda t: -t[0])
    return out, nb_h, nb_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--ks", default="5,10,20,30,40,60,90,135,225,450")
    ap.add_argument("--out", default="/root/ckpt/prefix_curve.json")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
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
    print(f"数据集 {total} 帧，本次 {len(idxs)} 帧，k 档 {ks}", flush=True)

    pols = [f"k{k}" for k in ks] + ["full"]
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    meta = {p: {"bytes": [], "n": [], "zero_max": [], "zero_mean": []} for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, keep=None):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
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
            ranked, nb_h, nb_w = rank_blocks(x, args.cells)
            L = x.shape[0]

            for k in ks:
                keep = np.zeros((L, nb_h, nb_w), dtype=bool)
                keep[0, :, :] = True
                sel = ranked[:k]
                for e, nb, mx, l, bh, bw in sel:
                    keep[l, bh, bw] = True
                res = run(batch, keep=keep)
                gtf = res[4] if len(res) >= 5 else res[3]
                p = f"k{k}"
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                meta[p]["bytes"].append(int(sum(s[1] for s in sel)))
                meta[p]["n"].append(len(sel))
                meta[p]["zero_max"].append(int(sum(1 for s in sel if s[2] == 0.0)))
                meta[p]["zero_mean"].append(int(sum(1 for s in sel if s[0] == 0.0)))

            gtf = res_full[4] if len(res_full) >= 5 else res_full[3]
            for th in (0.3, 0.5, 0.7):
                eval_utils.caluclate_tp_fp(res_full[0], res_full[1], gtf, stats["full"], th)
            meta["full"]["bytes"].append(0)
            meta["full"]["n"].append(len(ranked))
            meta["full"]["zero_max"].append(int(sum(1 for s in ranked if s[2] == 0.0)))
            meta["full"]["zero_mean"].append(int(sum(1 for s in ranked if s[0] == 0.0)))

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/p_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        m = meta[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks_per_frame": round(float(np.mean(m["n"])), 1),
                     "avg_bytes": int(np.mean(m["bytes"])),
                     "weakest_block_is_zero": int(np.mean(m["zero_max"])),
                     "allzero_blocks": int(np.mean(m["zero_mean"]))}
        print(f"  {p:6s} AP30/50/70={a} 块/帧={report[p]['blocks_per_frame']:6.1f} "
              f"字节={report[p]['avg_bytes']:8d} 尾部全零块={report[p]['allzero_blocks']:5.1f} "
              f"尾部max=0={report[p]['weakest_block_is_zero']:5.1f}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "elapsed_s": round(el, 1), "cells": args.cells,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
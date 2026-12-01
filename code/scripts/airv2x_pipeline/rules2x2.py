#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.1：选块规则 2×2 对照（三家第 2 轮共识的第 1 个实验）

问题：贪心「装不下就跳过继续找」(skip) 会往预算剩余里塞大量便宜的低能量块；
      改成「装不下就停」(stop) 之后集合随预算单调嵌套，前缀深度成为干净自变量。
      填充块到底在加分还是掉分？这是 AP 由「前缀深度」还是「剩字节装什么」决定的分水岭。

本脚本跑 5 档（136 帧等间隔）：
  A skip_t0     现规则，τ=0
  B stop_t0     装不下就停，τ=0
  C skip_t01    现规则，τ=0.1（= 全集里 33.92 那个设置）
  D stop_t01    装不下就停，τ=0.1
  E eb_t0       能量/字节贪心（skip 式），τ=0   ← 顺手验 Gemini 的预测

同时记录：每帧块数、字节利用率、尾部浪费（stop 规则下）、前缀深度 p0/p1。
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


def candidates(feat, cells, tau, header_bytes=8):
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
                            BM.block_bytes(blk, tau=tau, header_bytes=header_bytes),
                            l, bh, bw))
    return out, nb_h, nb_w


def greedy(cand, L, nb_h, nb_w, budget, mode, key):
    """mode: 'skip' 装不下跳过继续找；'stop' 装不下就停。
    key: 'energy' 按能量降序；'eb' 按能量/字节降序。"""
    if key == "eb":
        order = sorted(cand, key=lambda t: -(t[0] / max(1, t[1])))
    else:
        order = sorted(cand, key=lambda t: -t[0])
    keep = np.zeros((L, nb_h, nb_w), dtype=bool)
    keep[0, :, :] = True
    used, n, prefix, stopped_at = 0, 0, 0, None
    for i, (e, nb, l, bh, bw) in enumerate(order):
        if used + nb > budget:
            if mode == "stop":
                stopped_at = i
                break
            continue
        used += nb
        keep[l, bh, bw] = True
        n += 1
        if stopped_at is None:
            prefix += 1
    return keep, {"take": n, "used": int(used), "prefix": prefix,
                  "waste": int(budget - used), "n_cand": len(cand)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/rules2x2.json")
    args = ap.parse_args()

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

    idxs = list(range(0, len(ds), args.stride))[:args.frames]
    # (name, tau 或 None 表示不量化, mode, key)
    pols = [("full", None, None, None),
            ("skip_t0", 0.0, "skip", "energy"),
            ("stop_t0", 0.0, "stop", "energy"),
            ("skip_t01", 0.1, "skip", "energy"),
            ("stop_t01", 0.1, "stop", "energy"),
            ("eb_t0", 0.0, "skip", "eb")]

    stats = {p[0]: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    agg = {p[0]: [] for p in pols}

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
            res_full = run(batch)
            feat = BM.last_feat()
            if feat is None:
                continue
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells

            cand0, _, _ = candidates(x, args.cells, 0.0)
            cand1, _, _ = candidates(x, args.cells, 0.1)
            for name, tau, mode, key in pols:
                if name == "full":
                    res = res_full
                    info = {"take": len(cand0), "used": 0, "prefix": len(cand0),
                            "waste": 0, "n_cand": len(cand0)}
                else:
                    cand = cand0 if tau == 0.0 else cand1
                    keep, info = greedy(cand, L, nb_h, nb_w, args.budget, mode, key)
                    res = run(batch, keep=keep, tau=tau)
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[name], th)
                agg[name].append(info)

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for name, tau, mode, key in pols:
        sp = f"/root/ckpt/r_{name}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[name], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = agg[name]
        n = max(1, len(it))
        report[name] = {
            "AP30": a[0], "AP50": a[1], "AP70": a[2],
            "blocks_per_frame": round(float(np.mean([i["take"] for i in it])), 1),
            "blocks_min": int(min(i["take"] for i in it)),
            "blocks_max": int(max(i["take"] for i in it)),
            "prefix_per_frame": round(float(np.mean([i["prefix"] for i in it])), 1),
            "used_bytes": int(np.mean([i["used"] for i in it])),
            "waste_bytes": int(np.mean([i["waste"] for i in it])),
        }
        print(f"  {name:10s} AP30/50/70={a} 块/帧={report[name]['blocks_per_frame']:5.1f}"
              f"（{report[name]['blocks_min']}–{report[name]['blocks_max']}）"
              f" 前缀={report[name]['prefix_per_frame']:5.1f}"
              f" 用{report[name]['used_bytes']:6d}B 废{report[name]['waste_bytes']:6d}B", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "elapsed_s": round(el, 1),
                   "cells": args.cells, "budget": args.budget,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
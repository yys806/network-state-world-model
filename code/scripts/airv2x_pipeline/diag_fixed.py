#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.0：固定块集因子消融（拆开「多装块」与「截断」两个因素）

问题：136 帧上 τ=0.1 得 AP@0.5 = 34.83，比 τ=0 的 24.95 高约 10 点，非单调。
      是「截断让块更小、预算里装下更多块」带来的，还是「截断本身有去噪作用」？

做法：把选块集合**钉死**，只换块内处理方式。
      S0  = τ=0 选出的块集（约 20%）
      S01 = τ=0.1 选出的块集（约 23%）
      对同一个集合分别跑：原样（float）/ INT8 τ=0 / INT8 τ=0.1 / INT8 τ=0.15
      ⇒ 集合内变化 = 截断+量化效应；同处理跨集合 = 覆盖率效应。

同时记录（GPT 要求）：逐帧字节最大值（含 8 B 头）、保留能量比、通道消失比例、
保留块上的余弦相似度。

用法：
  python diag_fixed.py --frames 20 --stride 54 --cells 24 --budget 180000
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


def select_keep(feat, cells, tau, budget, header_bytes=8):
    """能量降序贪心装到 budget；返回 keep(L,nb_h,nb_w) 与逐帧字节统计。"""
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    cand = []
    for l in range(1, L):                 # ego 不传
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
    return keep, {"take": n_take, "remote": len(cand), "bytes": int(used),
                  "pct": round(n_take / max(1, len(cand)) * 100, 2)}


def kept_stats(feat, recon, keep, cells):
    """只在被保留的远端块上算保真度指标。"""
    if recon is None:
        return None
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    e_o = e_r = 0.0
    n_ch = dead = 0
    dot = no = nr = 0.0
    for l in range(1, L):
        for bh in range(nb_h):
            if not keep[l, bh].any():
                continue
            h0, h1 = bh * cells, min(H, (bh + 1) * cells)
            for bw in range(nb_w):
                if not keep[l, bh, bw]:
                    continue
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                a = feat[l, h0:h1, w0:w1, :].float()
                b = recon[l, h0:h1, w0:w1, :].float()
                e_o += float((a * a).sum())
                e_r += float((b * b).sum())
                dot += float((a * b).sum())
                no += float((a * a).sum())
                nr += float((b * b).sum())
                z = (b.abs().sum(dim=(0, 1)) == 0) & (a.abs().sum(dim=(0, 1)) > 0)
                dead += int(z.sum())
                n_ch += int(a.shape[-1])
    cos = dot / max(1e-12, (no ** 0.5) * (nr ** 0.5))
    return {"energy_ratio": round(e_r / max(1e-12, e_o), 4),
            "cos_kept": round(cos, 4),
            "chan_dead_ratio": round(dead / max(1, n_ch), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--stride", type=int, default=54)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="/root/ckpt/diag_fixed.json")
    args = ap.parse_args()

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
    idxs = list(range(0, total, args.stride))[:args.frames]
    print(f"数据集 {total} 帧，本次 {len(idxs)} 帧：{idxs}", flush=True)

    # (策略名, 用哪个集合, 量化 tau 或 None)
    pols = [
        ("full_float",  None, None),
        ("S0_float",    "S0", None),
        ("S0_q_t0",     "S0", 0.0),
        ("S0_q_t01",    "S0", 0.1),
        ("S0_q_t015",   "S0", 0.15),
        ("S01_float",   "S01", None),
        ("S01_q_t0",    "S01", 0.0),
        ("S01_q_t01",   "S01", 0.1),
        ("S01_q_t015",  "S01", 0.15),
    ]
    stats = {p[0]: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    kept = {p[0]: {"take": 0, "remote": 0, "bytes": 0, "max_bytes": 0} for p in pols}
    fstats = {p[0]: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        collate_fn=lambda b: b[0])

    def run(batch, keep=None, tau=None, cells=24):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            if tau is not None:
                BM.set_quant(tau=tau, bits=8, cells=cells)
            BM.set_blocks(expand_keep(keep, cells, Hf, Wf).to(dev))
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

            keep0, info0 = select_keep(x, args.cells, 0.0, args.budget)
            keep1, info1 = select_keep(x, args.cells, 0.1, args.budget)
            sets = {"S0": (keep0, info0), "S01": (keep1, info1)}

            for name, setname, tau in pols:
                if setname is None:
                    res, kinfo = res_full, None
                    fs = None
                else:
                    keep, kinfo = sets[setname]
                    res = run(batch, keep=keep, tau=tau, cells=args.cells)
                    fs = kept_stats(x, BM.last_recon()[0].detach()
                                    if BM.last_recon() is not None else None,
                                    keep, args.cells) if tau is not None else None
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[name], th)
                if kinfo:
                    kept[name]["take"] += kinfo["take"]
                    kept[name]["remote"] += kinfo["remote"]
                    kept[name]["bytes"] += kinfo["bytes"]
                    kept[name]["max_bytes"] = max(kept[name]["max_bytes"], kinfo["bytes"])
                if fs:
                    fstats[name].append(fs)

            el = time.time() - t0
            print(f"  {step+1}/{len(idxs)}  {el/(step+1):.2f}s/帧  "
                  f"S0={info0['pct']}%/{info0['bytes']}B  S01={info1['pct']}%/{info1['bytes']}B",
                  flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，用时 {el:.0f}s", flush=True)

    report = {}
    for name, _, _ in pols:
        sp = f"/root/ckpt/diag_{name}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[name], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        k = kept[name]
        n = max(1, len(idxs))
        fs = fstats[name]
        agg = {}
        if fs:
            for key in ("energy_ratio", "cos_kept", "chan_dead_ratio"):
                agg[key] = round(float(np.mean([f[key] for f in fs])), 4)
        report[name] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                        "keep_blocks": k["take"], "remote_blocks": k["remote"],
                        "keep_pct": round(k["take"] / max(1, k["remote"]) * 100, 2),
                        "avg_bytes_per_frame": int(k["bytes"] / n),
                        "max_bytes_per_frame": int(k["max_bytes"]),
                        "over_budget_frames": None,
                        **agg}
        print(f"  {name:12s} AP30/50/70={a}  保留{k['take']/max(1,k['remote'])*100:5.1f}%  "
              f"均{k['bytes']/n:9.0f}B 最大{k['max_bytes']:8d}B  {agg}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": idxs, "elapsed_s": round(el, 1), "cells": args.cells,
                   "budget": args.budget, "header_bytes": 8, "results": report},
                  fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}", flush=True)


if __name__ == "__main__":
    main()

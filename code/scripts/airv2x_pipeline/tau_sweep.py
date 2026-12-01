#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.0：τ 扫描建表（给「自适应压缩强度」提供最优曲线）

目的：把「每帧预算 B → 最优截断率 τ」这条表建出来。
  1. 每个 (B, τ) 组合实测 AP@0.3/0.5/0.7；
  2. 落盘逐帧 tp/fp，供事后配对 bootstrap（此前几批没存，无法补）；
  3. 顺带记录每帧「装了几块」与「实际字节」，供发送端判据建模。

矩阵：B ∈ {90, 180, 360, 720} KB × τ ∈ {0, 0.05, 0.1, 0.15, 0.25, 0.4}
      + 一个「偷看答案」的 oracle 点（每帧在各 τ 里取最优，离线算，不额外推理）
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
    return keep, {"take": n, "used": int(used), "waste": int(budget - used)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="92160,184320,368640,737280")
    ap.add_argument("--taus", default="0,0.05,0.1,0.15,0.25,0.4")
    ap.add_argument("--out", default="/root/ckpt/tau_sweep.json")
    ap.add_argument("--pickle", default="/root/ckpt/tau_sweep_tpfp.pkl")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    pols = [f"B{b//1024}_t{t}" for b in budgets for t in taus]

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
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧；预算 {[b//1024 for b in budgets]} KB；τ={taus}",
          flush=True)
    print(f"配置数 {len(pols)}，预计 {len(pols)*len(idxs)*0.8/60:.0f}–{len(pols)*len(idxs)*1.3/60:.0f} 分钟",
          flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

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
            run(batch)
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()

            for B in budgets:
                for t in taus:
                    keep, inf = stop_select(x, args.cells, t, B)
                    res = run(batch, keep=keep, tau=t)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"B{B//1024}_t{t}"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    info[p].append(inf)

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    rows = {b: [] for b in budgets}
    for p in pols:
        sp = f"/root/ckpt/t_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = info[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks": round(float(np.mean([i["take"] for i in it])), 1),
                     "used": int(np.mean([i["used"] for i in it]))}
        b = int(p.split("_")[0][1:]) * 1024
        t = float(p.split("_t")[1])
        rows[b].append((t, report[p]["AP50"], report[p]["AP70"], report[p]["blocks"]))

    print("\n=== 预算 × τ → AP@0.5（括号内块数）===")
    for b in budgets:
        line = f"{b//1024:4d} KB: "
        for t, ap50, ap70, nb in sorted(rows[b]):
            line += f"τ{t:g}→{ap50:5.2f}({nb:5.1f})  "
        print(line, flush=True)

    print("\n=== 预算 × τ → AP@0.7 ===")
    for b in budgets:
        line = f"{b//1024:4d} KB: "
        for t, ap50, ap70, nb in sorted(rows[b]):
            line += f"τ{t:g}→{ap70:5.2f}  "
        print(line, flush=True)

    print("\n=== 每档最优（偷看答案的上限）===")
    oracle = {}
    for b in budgets:
        best = max(rows[b], key=lambda r: r[1])
        oracle[b] = {"tau": best[0], "AP50": best[1], "AP70": best[2], "blocks": best[3]}
        print(f"  {b//1024:4d} KB 最优 τ={best[0]:g}  AP@0.5={best[1]:.2f}  "
              f"AP@0.7={best[2]:.2f}  块={best[3]:.1f}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budgets": budgets, "taus": taus,
                   "results": report, "oracle_per_budget": oracle}, fh,
                  ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "stats": stats}, fh)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
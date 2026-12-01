#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.5：覆盖型基线（全图保真度换覆盖度）

字节审计已测出：24 格块下全图 450 块的字节随 τ 下降——
  τ=0 4939 KB / 0.1 2281 / 0.3 621 / 0.5 309 / 0.7 220 / 0.9 125 / 0.95 约 100 KB
所以「全图都发、但整体降保真」在 180 KB 下是可行的。本脚本测三件事：
  A 全图覆盖：所有块同一个 τ，不丢块（τ 取全图字节刚好 ≤ 预算的最大值档）
  B 粗层+精修：全图 τ_c 打底 + 剩余预算给能量前缀的块用 τ=0
  C 对照：我们 2.2.3 的同预算曲线（不重跑，直接引用）

预算档：180 / 360 / 720 KB；τ_c 取 0.9 / 0.7 / 0.5（依次对应能装下的预算）。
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
import v2xvit_blockmask_v4 as BM                                  # noqa: E402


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


def grid_blocks(feat, cells):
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
                if blk.numel():
                    out.append((float(blk.abs().mean()), l, bh, bw, blk))
    return out, nb_h, nb_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="184320,368640,737280")
    ap.add_argument("--taus", default="0.9,0.7,0.5")
    ap.add_argument("--out", default="/root/ckpt/coverage.json")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    ctaus = [float(x) for x in args.taus.split(",")]
    pols = []
    for ct in ctaus:
        for B in budgets:
            pols.append(f"cov_c{ct}_B{B//1024}K")          # 全图同 τ
            pols.append(f"cr_c{ct}_B{B//1024}K")           # 粗层 + 精修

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
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧，预算 {[b//1024 for b in budgets]} KB，"
          f"粗档 {ctaus}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map=None):
        BM.clear_blocks()
        BM.clear_quant()
        if tau_map is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            BM.set_quant_map(tau_map, bits=8, cells=args.cells)
            k = torch.ones(1, tau_map.shape[0], Hf, Wf, device=dev, dtype=torch.bool)
            BM.set_blocks(k)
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
            cand, nb_h, nb_w = grid_blocks(x, args.cells)
            L = x.shape[0]
            base = np.zeros((L, nb_h, nb_w), dtype=np.float32)
            base[0, :, :] = 1.0

            for ct in ctaus:
                bc = {(l, bh, bw): BM.block_bytes(blk, tau=ct) for _, l, bh, bw, blk in cand}
                bf = {(l, bh, bw): BM.block_bytes(blk, tau=0.0) for _, l, bh, bw, blk in cand}
                coarse_bytes = sum(bc.values())
                for B in budgets:
                    # A 全图同 τ（不丢块）
                    tm = base.copy()
                    tm[1:, :, :] = ct
                    res = run(batch, tau_map=tm)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"cov_c{ct}_B{B//1024}K"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    info[p].append({"used": int(coarse_bytes), "fine": 0})

                    # B 粗层 + 精修（粗层超出预算则跳过精修，仍记粗层字节）
                    used, sel = coarse_bytes, set()
                    if coarse_bytes <= B:
                        for e, l, bh, bw, blk in sorted(cand, key=lambda t: -t[0]):
                            extra = bf[(l, bh, bw)] - bc[(l, bh, bw)]
                            if used + extra > B:
                                continue
                            used += extra
                            sel.add((l, bh, bw))
                    tm = base.copy()
                    for l in range(1, L):
                        for bh in range(nb_h):
                            for bw in range(nb_w):
                                tm[l, bh, bw] = 0.0 if (l, bh, bw) in sel else ct
                    res = run(batch, tau_map=tm)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"cr_c{ct}_B{B//1024}K"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    info[p].append({"used": int(used), "fine": len(sel)})

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/cv_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = info[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "bytes_per_frame": int(np.mean([i["used"] for i in it])),
                     "fine_blocks": round(float(np.mean([i["fine"] for i in it])), 1)}
        print(f"  {p:15s} AP30/50/70={a} 用{report[p]['bytes_per_frame']:7d}B "
              f"精细块={report[p]['fine_blocks']:6.1f}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budgets": budgets, "coarse_taus": ctaus,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
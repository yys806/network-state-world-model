# -*- coding: utf-8 -*-
"""诊断：小字节高能 vs 大字节高能 —— 层占比、GT覆盖、能量/字节关系"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np
blk = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
gt4 = {r["frame"]: r for r in json.load(open(str(_repo / "code/artifacts/legacy/scratch/gt_blocks.json")))["rows"]}
NBH, NBW, HDR, CAP = 5, 15, 8, 3125
print(f"{'臂':>16s} {'层分布(1-5)':>22s} {'GT覆盖':>7s} {'字节/块':>8s} {'能量/块':>9s}")
for name in ("全部块前9", "≤3125B前9", "热点最近9"):
    lay = np.zeros(6); cov = []; bpb = []; epb = []
    for r in blk:
        s, e = np.array(r["sizes"]), np.array(r["energies"])
        cells = [(i//(NBH*NBW), (i%(NBH*NBW))//NBW, i%NBW) for i in range(len(s))]
        idx = lambda c: c[0]*NBH*NBW + c[1]*NBW + c[2]
        if name == "全部块前9":
            sel = sorted(cells, key=lambda c: -e[idx(c)])[:9]
        elif name == "≤3125B前9":
            pool = [c for c in cells if s[idx(c)] <= CAP]
            sel = sorted(pool, key=lambda c: -e[idx(c)])[:9]
        else:
            pool = [c for c in cells if s[idx(c)] <= CAP]
            t1 = max(pool, key=lambda c: e[idx(c)])
            sel = sorted(pool, key=lambda c: max(abs(c[1]-t1[1]), abs(c[2]-t1[2])))[:9]
        for c in sel: lay[c[0]] += 1
        bpb.append(np.mean([s[idx(c)] for c in sel])); epb.append(np.mean([e[idx(c)] for c in sel]))
        gt_ij = set((i, j) for i, j in gt4[r["frame"]]["gt_ij"])
        cov.append(len({(c[1], c[2]) for c in sel} & gt_ij))
    print(f"{name:>16s} {np.round(lay[1:]/lay.sum(), 2)}  {np.mean(cov):7.2f} {np.mean(bpb):8.0f} {np.mean(epb):9.1f}")

# 块级：字节 vs 能量 vs 是否命中 GT
xs, ys, hit = [], [], []
for r in blk:
    s, e = r["sizes"], r["energies"]
    gt_ij = set((i, j) for i, j in gt4[r["frame"]]["gt_ij"])
    for i in range(len(s)):
        c = (i//(NBH*NBW), (i%(NBH*NBW))//NBW, i%NBW)
        xs.append(s[i]); ys.append(e[i]); hit.append(1 if (c[1], c[2]) in gt_ij else 0)
xs, ys, hit = np.array(xs), np.array(ys), np.array(hit)
print(f"\n块级相关：log字节 vs 能量 r = {np.corrcoef(np.log1p(xs), ys)[0,1]:.3f}")
for lo, hi in ((8, 100), (100, 3125), (3125, 8000), (8000, 10**6)):
    m = (xs >= lo) & (xs < hi)
    print(f"{lo:5d}–{hi:7d}B  块数 {m.sum():6d}  能量中位 {np.median(ys[m]):7.1f}  命中GT {hit[m].mean():6.2%}")

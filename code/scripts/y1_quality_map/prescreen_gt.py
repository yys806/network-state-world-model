# -*- coding: utf-8 -*-
"""预筛：两臂选块的 GT 覆盖率对比（零 GPU）"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json, sys
import numpy as np

blocks = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
gts = {r["frame"]: r for r in json.load(open(str(_repo / "code/artifacts/legacy/scratch/gt_blocks.json")))["rows"]}
NBH, NBW = 5, 15
LAYERS = 6
HDR = 8

def select(sizes, energies, budget, key, with_header=True):
    order = sorted(range(len(sizes)), key=lambda i: -key(i))
    sel, used = [], 0
    for i in order:
        cost = sizes[i] if with_header else max(sizes[i] - HDR, 1)
        if used + cost <= budget:
            sel.append(i); used += cost
    return sel

def covered(sel, frame):
    """选中的块覆盖了多少 GT 框（按 (i,j) 空间格去重）"""
    g = gts[frame]
    gt_ij = set((i, j) for i, j in g["gt_ij"])
    hit = set()
    for idx in sel:
        l = idx // (NBH * NBW); rest = idx % (NBH * NBW)
        i, j = rest // NBW, rest % NBW
        if (i, j) in gt_ij:
            hit.add((i, j))
    return len(hit), len(gt_ij)

print(f"{'预算':>7s} {'臂':>6s} {'选中块':>7s} {'GT覆盖':>7s} {'覆盖率':>7s} {'用字节':>8s}")
for B in (5120, 10240, 20480, 40960):
    for name, key in (("能量", lambda i: None), ("密度", lambda i: None)):
        pass
    rows = []
    for arm, keyf in (("能量", lambda i, s, e: e[i]), ("密度", lambda i, s, e: e[i] / (s[i] + HDR))):
        cov, tot, nb, ub = [], [], [], []
        for r in blocks:
            s, e = r["sizes"], r["energies"]
            sel = select(s, e, B, lambda i: keyf(i, s, e))
            c, t = covered(sel, r["frame"])
            cov.append(c); tot.append(t); nb.append(len(sel)); ub.append(sum(s[i] for i in sel))
        print(f"{B//1024:5d}kB {arm:>4s} {np.mean(nb):7.1f} {np.mean(cov):7.2f} {np.mean(np.array(cov)/np.maximum(np.array(tot),1)):7.1%} {np.mean(ub):8.0f}")
        rows.append((arm, np.mean(cov), np.mean(np.array(cov)/np.maximum(np.array(tot),1))))
    d = rows[1][1] - rows[0][1]
    print(f"         → 密度 − 能量：GT 覆盖 {d:+.2f} 个")

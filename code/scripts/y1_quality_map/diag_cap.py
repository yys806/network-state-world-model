# -*- coding: utf-8 -*-
"""排雷：不同上限选中块的层分布/GT覆盖/空间跨度（零 GPU，400-499）"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np
blk = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
gt4 = {r["frame"]: r for r in json.load(open(str(_repo / "code/artifacts/legacy/scratch/gt_blocks.json")))["rows"]}
NBH, NBW, K = 5, 15, 9
print(f"{'上限':>8s} {'层1-5占比':>22s} {'GT覆盖':>7s} {'覆盖格':>7s} {'x跨度':>6s} {'y跨度':>6s} {'字节/块':>8s}")
for cap in (1600, 3125, 6000, 10**9):
    lay = np.zeros(6); cov=[]; ncov=[]; xs=[]; ys=[]; bp=[]
    for r in blk:
        s, e = r["sizes"], r["energies"]
        cells = [(i//(NBH*NBW), (i%(NBH*NBW))//NBW, i%NBW) for i in range(len(s))]
        pool = [c for c in cells if s[c[0]*NBH*NBW+c[1]*NBW+c[2]] <= cap]
        sel = sorted(pool, key=lambda c: -e[c[0]*NBH*NBW+c[1]*NBW+c[2]])[:K]
        for c in sel: lay[c[0]] += 1
        gt_ij = set((i,j) for i,j in gt4[r["frame"]]["gt_ij"])
        hit = {(c[1],c[2]) for c in sel} & gt_ij
        cov.append(len(hit)); ncov.append(len(gt_ij))
        xs.append(max(c[2] for c in sel)-min(c[2] for c in sel))
        ys.append(max(c[1] for c in sel)-min(c[1] for c in sel))
        bp.append(np.mean([s[c[0]*NBH*NBW+c[1]*NBW+c[2]] for c in sel]))
    lbl = "不限" if cap>10**8 else f"{cap//1024}k" if cap>=1024 else f"{cap}B"
    print(f"{lbl:>8s} {str(np.round(lay[1:]/lay.sum(),2)):>22s} {np.mean(cov):7.2f} {np.mean(ncov):7.2f} {np.mean(xs):6.1f} {np.mean(ys):6.1f} {np.mean(bp):8.0f}")

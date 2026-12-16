# -*- coding: utf-8 -*-
"""诊断：三臂选中块的空间分布（是否挤在一处）"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np

blk = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
gt4 = {r["frame"]: r for r in json.load(open(str(_repo / "code/artifacts/legacy/scratch/gt_blocks.json")))["rows"]}
NBH, NBW, HDR, B, CAP = 5, 15, 8, 20480, 3125

print(f"{'臂':>9s} {'非空块':>6s} {'x跨度':>7s} {'y跨度':>7s} {'GT覆盖':>7s} {'覆盖率':>7s}")
for arm in ("energy", "density", "smallblk"):
    nbl, xs, ys, cov, tot = [], [], [], [], []
    for r in blk:
        f = r["frame"]; s = r["sizes"]; e = r["energies"]
        cells = [(idx//(NBH*NBW), (idx%(NBH*NBW))//NBW, idx%NBW) for idx in range(len(s))]
        if arm == "energy": key = lambda c: e[c[0]*NBH*NBW + c[1]*NBW + c[2]]
        elif arm == "density": key = lambda c: e[c[0]*NBH*NBW+c[1]*NBW+c[2]] / (s[c[0]*NBH*NBW+c[1]*NBW+c[2]] + HDR)
        else: key = lambda c: e[c[0]*NBH*NBW + c[1]*NBW + c[2]]
        order = sorted(cells, key=lambda c: -key(c))
        sel, used = [], 0
        for c in order:
            i0 = c[0]*NBH*NBW + c[1]*NBW + c[2]
            if arm == "smallblk" and s[i0] > CAP: continue
            if used + s[i0] <= B: sel.append(c); used += s[i0]
        ne = [c for c in sel if s[c[0]*NBH*NBW+c[1]*NBW+c[2]] > HDR]
        nbl.append(len(ne))
        if ne:
            xs.append(max(c[2] for c in ne) - min(c[2] for c in ne))
            ys.append(max(c[1] for c in ne) - min(c[1] for c in ne))
        gt_ij = set((i, j) for i, j in gt4[f]["gt_ij"])
        hit = {(c[1], c[2]) for c in ne} & gt_ij
        cov.append(len(hit)); tot.append(len(gt_ij))
    print(f"{arm:>9s} {np.mean(nbl):6.1f} {np.mean(xs):7.1f} {np.mean(ys):7.1f} {np.mean(cov):7.2f} {np.mean(np.array(cov)/np.maximum(np.array(tot),1)):7.1%}")

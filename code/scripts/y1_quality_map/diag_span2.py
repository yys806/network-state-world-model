# -*- coding: utf-8 -*-
"""机制核实：选块规则的 x 跨度（大块 vs 小块）"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np
blk = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
NBH, NBW, HDR, CAP = 5, 15, 8, 3125
for name in ("全部块取前9", "只许≤3125B取前9"):
    xs, ys = [], []
    for r in blk:
        s, e = r["sizes"], r["energies"]
        cells = [(i//(NBH*NBW), (i%(NBH*NBW))//NBW, i%NBW) for i in range(len(s))]
        pool = cells if name.startswith("全部") else [c for c in cells if s[c[0]*NBH*NBW+c[1]*NBW+c[2]] <= CAP]
        order = sorted(pool, key=lambda c: -e[c[0]*NBH*NBW+c[1]*NBW+c[2]])[:9]
        xs.append(max(c[2] for c in order) - min(c[2] for c in order))
        ys.append(max(c[1] for c in order) - min(c[1] for c in order))
    print(f"{name:14s} x跨度 {np.mean(xs):5.1f}  y跨度 {np.mean(ys):5.1f}")

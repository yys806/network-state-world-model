# -*- coding: utf-8 -*-
"""查 EGO_ONLY 的框到底错在哪：逐框最大 IoU"""
import pickle, sys
import numpy as np
from shapely.geometry import MultiPoint

def poly(c):
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]
    q = MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area > 0 else None

def iou(a, b):
    if a is None or b is None: return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0

def nb(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    return np.zeros((0, 8, 3)) if a.size % 24 else a.reshape(-1, 8, 3)

raws = pickle.load(open(sys.argv[1], "rb"))
for arm in ("EGO_ONLY", "FULL", "LEDGER"):
    sel = [r for r in raws if r["arm"] == arm][:1]
    if not sel: continue
    r = sel[0]
    bx, gt = nb(r["box"]), nb(r["gt"])
    gp = [poly(c) for c in gt]
    print(f"=== {arm} 帧{r['frame']}: 框 {len(bx)}, GT {len(gt)}")
    for i in range(min(len(bx), 6)):
        b = poly(bx[i])
        ious = [iou(b, g) for g in gp]
        print(f"   框{i} 分数{float(r['score'][i]):.3f} 最大IoU {max(ious) if ious else 0:.3f}")

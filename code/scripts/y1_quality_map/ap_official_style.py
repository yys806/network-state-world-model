# -*- coding: utf-8 -*-
"""按官方实现复刻：convert_format 取前 4 角点 + VOC2010 全点插值"""
import pickle, sys, collections
import numpy as np
from shapely.geometry import Polygon, MultiPoint

def poly4(c):   # 官方 convert_format：取 XY 前 4 点
    try:
        q = Polygon([(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)[:4]])
        return q if q.is_valid else q.buffer(0)
    except Exception:
        return None

def poly8(c):   # 我原来的：8 角点凸包
    try:
        q = MultiPoint([(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]).convex_hull
        return q if q.is_valid and q.area > 0 else None
    except Exception:
        return None

def iou(a, b):
    if a is None or b is None: return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0

def nb(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    return np.zeros((0, 8, 3)) if (a.size == 0 or a.size % 24) else a.reshape(-1, 8, 3)

def ap(recs, polyf):
    dets, ngt = [], 0
    for sid, r in enumerate(recs):
        gts = [g for g in (polyf(c) for c in nb(r["gt"])) if g is not None]
        ngt += len(gts)
        bx = nb(r["box"]); sc = np.asarray(r["score"], dtype=float).reshape(-1)
        for k in range(len(bx)):
            dets.append((float(sc[k]), sid, polyf(bx[k]), gts))
    if ngt == 0 or not dets: return float("nan")
    dets.sort(key=lambda t: -t[0])
    matched = collections.defaultdict(set); tp = fp = 0; rec, prec = [], []
    for s, sid, dp, gts in dets:
        best, bj = -1.0, -1
        for j, g in enumerate(gts):
            if j in matched[sid]: continue
            v = iou(dp, g)
            if v > best: best, bj = v, j
        if best >= 0.5 and bj >= 0: matched[sid].add(bj); tp += 1
        else: fp += 1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    mr = [0.0] + rec + [1.0]; mp = [0.0] + prec + [0.0]
    for i in range(len(mp)-2,-1,-1): mp[i] = max(mp[i], mp[i+1])
    tot = 0.0
    for i in range(1, len(mr)):
        if mr[i] != mr[i-1]: tot += (mr[i]-mr[i-1]) * mp[i]
    return tot

raws = pickle.load(open(sys.argv[1], "rb"))
arms = sorted({r["arm"] for r in raws}); frames = sorted({r["frame"] for r in raws})
print(f"{'臂':10s} {'前4角点(官方口径)':>18s} {'8角点凸包(我的)':>16s} {'差':>8s}")
for a in arms:
    recs = [r for r in raws if r["arm"] == a]
    x, y = ap(recs, poly4)*100, ap(recs, poly8)*100
    print(f"{a:10s} {x:18.2f} {y:16.2f} {x-y:+8.2f}")

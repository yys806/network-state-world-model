# -*- coding: utf-8 -*-
"""债2：AP 口径对齐——全点插值 vs 40 点插值（OpenCOOD/VOC 口径）"""
import pickle, sys, collections
import numpy as np
from shapely.geometry import MultiPoint

def poly(c):
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]
    q = MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area > 0 else None

def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0

def nb(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    return np.zeros((0, 8, 3)) if (a.size == 0 or a.size % 24) else a.reshape(-1, 8, 3)

def curves(recs, thr=0.5):
    dets, ngt = [], 0
    for sid, r in enumerate(recs):
        gts = [g for g in (poly(c) for c in nb(r["gt"])) if g is not None]
        ngt += len(gts)
        bx = nb(r["box"]); sc = np.asarray(r["score"], dtype=float).reshape(-1)
        for k in range(len(bx)):
            dets.append((float(sc[k]), sid, poly(bx[k]), gts))
    if ngt == 0 or not dets: return None
    dets.sort(key=lambda t: -t[0])
    matched = collections.defaultdict(set)
    tp = fp = 0; rec, prec = [], []
    for s, sid, dp, gts in dets:
        best, bj = -1.0, -1
        for j, g in enumerate(gts):
            if j in matched[sid]: continue
            v = iou(dp, g)
            if v > best: best, bj = v, j
        if best >= thr and bj >= 0: matched[sid].add(bj); tp += 1
        else: fp += 1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    return np.array(rec), np.array(prec)

def ap_allpoint(rc):
    rec, prec = rc
    mr = np.concatenate([[0],rec,[1]]); mp = np.concatenate([[0],prec,[0]])
    for i in range(len(mp)-2,-1,-1): mp[i] = max(mp[i], mp[i+1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))

def ap_40point(rc):
    rec, prec = rc
    mp = prec.copy()
    for i in range(len(mp)-2,-1,-1): mp[i] = max(mp[i], mp[i+1])
    q = np.linspace(0, 1, 41)[1:]
    out = []
    for t in q:
        idx = np.where(rec >= t)[0]
        out.append(mp[idx[0]] if len(idx) else 0.0)
    return float(np.mean(out))

raws = pickle.load(open(sys.argv[1], "rb"))
arms = sorted({r["arm"] for r in raws}); frames = sorted({r["frame"] for r in raws})
print("帧数", len(frames))
print(f"{'臂':10s} {'全点插值':>10s} {'40点插值':>10s} {'差':>8s}")
for a in arms:
    recs = [r for r in raws if r["arm"] == a and r["frame"] in frames]
    rc = curves(recs)
    if rc is None:
        print(f"{a:10s} {'nan':>10s}"); continue
    x, y = ap_allpoint(rc)*100, ap_40point(rc)*100
    print(f"{a:10s} {x:10.2f} {y:10.2f} {y-x:+8.2f}")

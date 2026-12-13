# -*- coding: utf-8 -*-
"""三臂 AP + 按帧 bootstrap 置信区间"""
import pickle, sys, collections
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
    return np.zeros((0, 8, 3)) if (a.size == 0 or a.size % 24) else a.reshape(-1, 8, 3)

def ap_for(recs, thr=0.5):
    dets, ngt = [], 0
    for sid, r in enumerate(recs):
        gts = [g for g in (poly(c) for c in nb(r["gt"])) if g is not None]
        ngt += len(gts)
        bx = nb(r["box"]); sc = np.asarray(r["score"], dtype=float).reshape(-1)
        for k in range(len(bx)):
            dets.append((float(sc[k]), sid, poly(bx[k]), gts))
    if ngt == 0 or not dets: return float("nan")
    dets.sort(key=lambda t: -t[0])
    matched = collections.defaultdict(set)
    tp = fp = 0; rec, prec = [], []
    for sc, sid, dp, gts in dets:
        best, bj = -1.0, -1
        for j, g in enumerate(gts):
            if j in matched[sid]: continue
            v = iou(dp, g)
            if v > best: best, bj = v, j
        if best >= thr and bj >= 0: matched[sid].add(bj); tp += 1
        else: fp += 1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    mr = np.concatenate([[0],rec,[1]]); mp = np.concatenate([[0],prec,[0]])
    for i in range(len(mp)-2,-1,-1): mp[i] = max(mp[i], mp[i+1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))

raws = pickle.load(open(sys.argv[1], "rb"))
arms = sorted({r["arm"] for r in raws})
frames = sorted({r["frame"] for r in raws})
by = {a: {r["frame"]: r for r in raws if r["arm"] == a} for a in arms}
print("帧数", len(frames))
for a in arms:
    print(f"{a}: AP@0.5 = {ap_for([by[a][f] for f in frames])*100:.2f}")

rng = np.random.default_rng(20261203)
def boot(a, b, n=200):
    d = []
    for _ in range(n):
        fs = [frames[i] for i in rng.integers(0, len(frames), len(frames))]
        d.append((ap_for([by[a][f] for f in fs]) - ap_for([by[b][f] for f in fs])) * 100)
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d > 0).mean())

for a, b in (("LEDGER","EGO_ONLY"), ("FULL","LEDGER"), ("FULL","EGO_ONLY")):
    if a in by and b in by:
        m, lo, hi, p = boot(a, b)
        print(f"{a} - {b}: Δ = {m:+.2f}  95%CI [{lo:+.2f}, {hi:+.2f}]  P(>0) = {p:.1%}")

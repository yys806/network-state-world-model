# -*- coding: utf-8 -*-
"""keep8 vs drop8：8 B 便宜块是否真有贡献"""
import pickle, sys, collections as C
import numpy as np
from shapely.geometry import MultiPoint

d = pickle.load(open(sys.argv[1], "rb")); raws = d["raws"]

def poly(c):
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]
    q = MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area > 0 else None
def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area/u if u > 0 else 0.0
def nb(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    return np.zeros((0,8,3)) if (a.size == 0 or a.size % 24) else a.reshape(-1,8,3)
def prep(r):
    bx = nb(r["box"]); sc = np.asarray(r["score"], dtype=float).reshape(-1)
    dets = sorted([(float(sc[k]), poly(bx[k])) for k in range(len(bx)) if poly(bx[k]) is not None], key=lambda t: -t[0])
    return dets, [g for g in (poly(c) for c in nb(r["gt"])) if g is not None]
def ap(items, thr=0.5):
    ngt = sum(len(g) for _, g in items)
    dets = [(s, sid, p) for sid, (dd, _) in enumerate(items) for s, p in dd]
    if ngt == 0 or not dets: return float("nan")
    dets.sort(key=lambda t: -t[0]); mt = C.defaultdict(set); tp = fp = 0; rec, prec = [], []
    for s, sid, p in dets:
        g_ = items[sid][1]; best, bj = -1.0, -1
        for j, g in enumerate(g_):
            if j in mt[sid]: continue
            v = iou(p, g)
            if v > best: best, bj = v, j
        if best >= thr and bj >= 0: mt[sid].add(bj); tp += 1
        else: fp += 1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    mr = np.concatenate([[0], rec, [1]]); mp = np.concatenate([[0], prec, [0]])
    for i in range(len(mp)-2, -1, -1): mp[i] = max(mp[i], mp[i+1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))

frames = sorted({r["frame"] for r in raws})
P = {a: {r["frame"]: prep(r) for r in raws if r["arm"] == a} for a in ("keep8", "drop8")}
for a in ("keep8", "drop8"):
    print(f"{a:6s} AP@0.5 = {ap([P[a][f] for f in frames])*100:.2f}  （块数均值 {np.mean([r['n'] for r in raws if r['arm']==a]):.1f}）")

rng = np.random.default_rng(11); CH = 10
blocks = [frames[i:i+CH] for i in range(0, len(frames), CH)]
out = []
for _ in range(200):
    pick = []
    for k in rng.integers(0, len(blocks), len(blocks)): pick += blocks[k]
    out.append((ap([P["keep8"][f] for f in pick]) - ap([P["drop8"][f] for f in pick]))*100)
o = np.array(out)
print(f"keep8 - drop8: Δ = {o.mean():+.2f}  95%CI [{np.percentile(o,2.5):+.2f}, {np.percentile(o,97.5):+.2f}]  P(>0) = {(o>0).mean():.1%}")

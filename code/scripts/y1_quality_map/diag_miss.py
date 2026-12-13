# -*- coding: utf-8 -*-
"""1.6k 档是漏检还是出框未过阈（复用 capsweep.pkl，零 GPU）"""
import pickle, sys
import numpy as np
from shapely.geometry import MultiPoint
d = pickle.load(open(sys.argv[1], "rb")); raws = d["raws"]
def poly(c):
    pts=[(float(p[0]),float(p[1])) for p in np.asarray(c).reshape(-1,3)]
    q=MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area>0 else None
def iou(a,b):
    u=a.union(b).area
    return a.intersection(b).area/u if u>0 else 0.0
def nb(x):
    a=np.asarray(x,dtype=float).reshape(-1)
    return np.zeros((0,8,3)) if (a.size==0 or a.size%24) else a.reshape(-1,8,3)
caps=sorted({r["cap"] for r in raws})
print(f"{'上限':>7s} {'出框数':>7s} {'最高分':>7s} {'中位分':>7s} {'GT数':>6s} {'IoU.1命中':>9s} {'IoU.3命中':>9s} {'IoU.5命中':>9s}")
for cap in caps:
    rs=[r for r in raws if r["cap"]==cap]
    nb_, mx, md, ngt, h1, h3, h5 = [], [], [], [], [], [], []
    for r in rs:
        bx=nb(r["box"]); sc=np.asarray(r["score"],dtype=float).reshape(-1)
        g=[x for x in (poly(c) for c in nb(r["gt"])) if x is not None]
        nb_.append(len(bx)); mx.append(sc.max() if sc.size else 0.0); md.append(np.median(sc) if sc.size else 0.0)
        ngt.append(len(g))
        for thr, acc in ((0.1,h1),(0.3,h3),(0.5,h5)):
            hit=0; used=set()
            for k in range(len(bx)):
                p=poly(bx[k])
                if p is None: continue
                for j,gg in enumerate(g):
                    if j in used: continue
                    if iou(p,gg)>=thr: used.add(j); hit+=1; break
            acc.append(hit)
    lbl="不限" if cap>10**8 else (f"{cap//1024}k" if cap>=1024 else f"{cap}B")
    print(f"{lbl:>7s} {np.mean(nb_):7.1f} {np.mean(mx):7.3f} {np.mean(md):7.3f} {np.mean(ngt):6.1f} {np.mean(h1):9.2f} {np.mean(h3):9.2f} {np.mean(h5):9.2f}")

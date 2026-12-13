# -*- coding: utf-8 -*-
"""误差分解：TP/FP/FN/中心误差"""
import pickle, sys
import numpy as np
from shapely.geometry import MultiPoint
d = pickle.load(open(sys.argv[1], "rb")); raws = d["raws"]
def poly(c):
    pts=[(float(p[0]),float(p[1])) for p in np.asarray(c).reshape(-1,3)]
    q=MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area>0 else None
def cen(c):
    pts=[(float(p[0]),float(p[1])) for p in np.asarray(c).reshape(-1,3)]
    return np.mean(pts,axis=0)
def iou(a,b):
    u=a.union(b).area
    return a.intersection(b).area/u if u>0 else 0.0
def nb(x):
    a=np.asarray(x,dtype=float).reshape(-1)
    return np.zeros((0,8,3)) if (a.size==0 or a.size%24) else a.reshape(-1,8,3)
print(f"{'上限':>7s} {'TP@.1':>6s} {'TP@.3':>6s} {'TP@.5':>6s} {'FP':>5s} {'FN':>5s} {'中心误差m':>9s}")
for cap in sorted({r["cap"] for r in raws}):
    rs=[r for r in raws if r["cap"]==cap]
    t1=t3=t5=fp=fn=0; errs=[]
    for r in rs:
        bx=nb(r["box"]); sc=np.asarray(r["score"],dtype=float).reshape(-1)
        order=np.argsort(-sc) if sc.size else []
        g=[(poly(c),cen(c)) for c in nb(r["gt"])]
        g=[x for x in g if x[0] is not None]
        used={0.1:set(),0.3:set(),0.5:set()}
        tpf={0.1:0,0.3:0,0.5:0}
        for k in order:
            p=poly(bx[k])
            if p is None: continue
            pc=cen(bx[k]); best=(0.0,-1)
            for j,(gg,gc) in enumerate(g):
                if j in used[0.3]: continue
                v=iou(p,gg)
                if v>best[0]: best=(v,j)
            if best[0]>=0.3 and best[1]>=0:
                used[0.3].add(best[1]); tpf[0.3]+=1
                errs.append(float(np.linalg.norm(pc-g[best[1]][1])))
            else: fp+=1
            for th in (0.1,0.5):
                for j,(gg,gc) in enumerate(g):
                    if j in used[th]: continue
                    if iou(p,gg)>=th: used[th].add(j); tpf[th]+=1; break
        t1+=tpf[0.1]; t3+=tpf[0.3]; t5+=tpf[0.5]
        fn+=max(len(g)-len(used[0.3]),0)
    lbl="不限" if cap>10**8 else (f"{cap//1024}k" if cap>=1024 else f"{cap}B")
    print(f"{lbl:>7s} {t1/len(rs):6.2f} {t3/len(rs):6.2f} {t5/len(rs):6.2f} {fp/len(rs):5.1f} {fn/len(rs):5.1f} {np.mean(errs) if errs else float('nan'):9.2f}")

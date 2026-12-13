# -*- coding: utf-8 -*-
"""并集测试结果"""
import pickle, sys, collections as C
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
def prep(r):
    bx=nb(r["box"]); sc=np.asarray(r["score"],dtype=float).reshape(-1)
    dets=sorted([(float(sc[k]),poly(bx[k])) for k in range(len(bx)) if poly(bx[k]) is not None],key=lambda t:-t[0])
    return dets,[g for g in (poly(c) for c in nb(r["gt"])) if g is not None]
def ap(items,thr=0.5):
    ngt=sum(len(g) for _,g in items)
    dets=[(s,sid,p) for sid,(dd,_) in enumerate(items) for s,p in dd]
    if ngt==0 or not dets: return float("nan")
    dets.sort(key=lambda t:-t[0]); mt=C.defaultdict(set); tp=fp=0; rec=[]; prec=[]
    for s,sid,p in dets:
        g_=items[sid][1]; best,bj=-1.0,-1
        for j,g in enumerate(g_):
            if j in mt[sid]: continue
            v=iou(p,g)
            if v>best: best,bj=v,j
        if best>=thr and bj>=0: mt[sid].add(bj); tp+=1
        else: fp+=1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    mr=np.concatenate([[0],rec,[1]]); mp=np.concatenate([[0],prec,[0]])
    for i in range(len(mp)-2,-1,-1): mp[i]=max(mp[i],mp[i+1])
    idx=np.where(mr[1:]!=mr[:-1])[0]
    return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))
arms=("cap512","cap1k","cap2k","cap3k","cap6k","dens","band512","band1k","band2k"); frames=sorted({r["frame"] for r in raws})
P={a:{r["frame"]:prep(r) for r in raws if r["arm"]==a} for a in arms}
for a in arms:
    rs=[r for r in raws if r["arm"]==a]
    print(f"{a:8s} 块数 {np.mean([r['n'] for r in rs]):5.1f} 字节 {np.mean([r['used'] for r in rs]):6.0f} AP@0.5 = {ap([P[a][f] for f in frames])*100:6.2f}")
rng=np.random.default_rng(13)
def boot(a,b,n=300):
    o=[]
    for _ in range(n):
        fs=[frames[i] for i in rng.integers(0,len(frames),len(frames))]
        o.append((ap([P[a][f] for f in fs])-ap([P[b][f] for f in fs]))*100)
    o=np.array(o); return o.mean(),np.percentile(o,2.5),np.percentile(o,97.5),(o>0).mean()
for a,b in (("dens","cap3k"),("cap2k","cap3k"),("cap1k","cap3k"),("band1k","cap1k")):
    m,lo,hi,p=boot(a,b)
    print(f"{a} − {b}: Δ={m:+.2f} CI[{lo:+.2f},{hi:+.2f}] P(>0)={p:.0%}")

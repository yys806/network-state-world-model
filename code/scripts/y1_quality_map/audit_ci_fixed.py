# -*- coding: utf-8 -*-
"""1.0.10 修复 audit_ci 重复帧 bug 并重算
bug：bootstrap 有放回抽样时，同一帧被抽中多次，matched[fr] 共享 → 第二份全判 FP
修法：每条记录分配唯一 slot id 作为匹配键
"""
import collections, pickle, sys, numpy as np
from shapely.geometry import Polygon

def poly(c):
    q = Polygon([(float(p[0]), float(p[1])) for p in c[:4]])
    return q if q.is_valid else q.buffer(0)

def iou(a, b):
    try:
        u = a.union(b).area
        return a.intersection(b).area / u if u > 0 else 0.0
    except Exception:
        return 0.0

def ap_for(recs, thr=0.5):
    """recs: list of (frame, boxes, scores, gts)，每条是独立副本，用 slot 序号区分"""
    dets, ngt = [], 0
    for sid, (fr, b, s, g) in enumerate(recs):
        ngt += len(g)
        gp = [poly(c) for c in g]
        for k in range(len(b)):
            dets.append((float(s[k]), sid, poly(b[k]), gp))
    if ngt == 0 or not dets:
        return float("nan")
    dets.sort(key=lambda t: -t[0])
    matched = collections.defaultdict(set)
    tps, fps = [], []
    for sc, sid, dp, gp in dets:
        best, bj = -1.0, -1
        for j, q in enumerate(gp):
            if j in matched[sid]:
                continue
            v = iou(dp, q)
            if v > best:
                best, bj = v, j
        if best >= thr and bj >= 0:
            matched[sid].add(bj); tps.append(1); fps.append(0)
        else:
            tps.append(0); fps.append(1)
    tp = np.cumsum(tps); fp = np.cumsum(fps)
    rec = tp / ngt; prec = tp / np.maximum(tp + fp, 1)
    mr = np.concatenate([[0], rec, [1]]); mp = np.concatenate([[0], prec, [0]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))

raws = pickle.load(open(sys.argv[1], "rb"))
by = collections.defaultdict(dict)
for r in raws:
    by[r["arm"]][r["frame"]] = (r["frame"], np.atleast_2d(r["box"]),
                                np.asarray(r["score"]).reshape(-1), np.atleast_2d(r["gt"]))
frames = sorted(set(by["G"]) & set(by["L"]))
def dAP(fs):
    return (ap_for([by["L"][f] for f in fs]) - ap_for([by["G"][f] for f in fs])) * 100

full = dAP(frames)
print(f"帧 {len(frames)}  全量 ΔAP = {full:+.3f}")

rng = np.random.default_rng(20261202)
d1 = [dAP([frames[i] for i in rng.integers(0, len(frames), len(frames))]) for _ in range(200)]
print(f"帧级 bootstrap: 均值 {np.mean(d1):+.3f}  95%CI [{np.percentile(d1,2.5):+.3f}, {np.percentile(d1,97.5):+.3f}]  中位 {np.median(d1):+.3f}")

blocks = [frames[i:i+10] for i in range(0, len(frames), 10)]
d2 = []
for _ in range(200):
    pick = rng.integers(0, len(blocks), len(blocks))
    d2.append(dAP([f for i in pick for f in blocks[i]]))
print(f"10帧块 bootstrap: 均值 {np.mean(d2):+.3f}  95%CI [{np.percentile(d2,2.5):+.3f}, {np.percentile(d2,97.5):+.3f}]  中位 {np.median(d2):+.3f}")
print(f"低于0的比例: 帧级 {np.mean(np.array(d1)<0):.1%}  块级 {np.mean(np.array(d2)<0):.1%}")

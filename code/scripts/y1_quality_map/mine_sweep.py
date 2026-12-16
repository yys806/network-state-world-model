# -*- coding: utf-8 -*-
"""排雷①：大块是不是背景（>3125B 块的 GT 命中率）+ 掩码覆盖率 + 分块 bootstrap"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import pickle, sys, json
import numpy as np

d = pickle.load(open(sys.argv[1], "rb"))
gts = {r["frame"]: r for r in json.load(open(sys.argv[2]))["rows"]}
NBH, NBW = 5, 15; HDR = 8; CAP = 3125

counts = d["counts"]
print("=== ① 三臂实发 ===")
for arm in ("energy", "density", "smallblk"):
    c = [x for x in counts if x["arm"] == arm]
    print(f"{arm:9s} 选中 {np.mean([x['n'] for x in c]):5.1f}  非空 {np.mean([x['nonempty'] for x in c]):5.1f}  用字节 {np.mean([x['used'] for x in c]):7.0f}")

print()
print("=== ② 块大小 vs GT 命中（用 300–399 的 GT 块网格）===")
print(f"{'块大小档':>12s} {'块数':>7s} {'落在GT格':>9s} {'命中率':>8s}")
import collections
buckets = collections.defaultdict(lambda: [0, 0])
for arm in ("energy", "density", "smallblk"):
    pass

# 需要 sizes/energies：重算太贵，用 ap3 里存的块信息不足 → 用 counts 里的 used 代替
# 直接用 blocks.json(400-499) 做块大小-命中率统计更稳
blk = json.load(open(str(_repo / "code/artifacts/experiments/hermes-yan-20261215/results/s8/blocks.json")))["rows"]
gt4 = {r["frame"]: r for r in json.load(open(str(_repo / "code/artifacts/legacy/scratch/gt_blocks.json")))["rows"]}
rows = []
for r in blk:
    f = r["frame"]; s = r["sizes"]; e = r["energies"]
    gt_ij = set((i, j) for i, j in gt4[f]["gt_ij"])
    for idx, size in enumerate(s):
        rest = idx % (NBH*NBW); i, j = rest//NBW, rest%NBW
        rows.append((size, 1 if (i, j) in gt_ij else 0, e[idx]))
rows = np.array([(r[0], r[1]) for r in rows], dtype=float)
for lo, hi in ((8, 100), (100, 1000), (1000, 3125), (3125, 8000), (8000, 99999)):
    m = (rows[:,0] >= lo) & (rows[:,0] < hi)
    n = int(m.sum()); hit = int(rows[m,1].sum())
    print(f"{lo:5d}–{hi:5d}B {n:7d} {hit:9d} {hit/max(n,1):8.2%}")

print()
print("=== ③ 10 帧分块 bootstrap（修时序自相关）===")
from shapely.geometry import MultiPoint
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
import collections as C
def ap_prepped(items, thr=0.5):
    ngt = sum(len(g) for _, g in items)
    dets = [(s, sid, p) for sid, (dd, _) in enumerate(items) for s, p in dd]
    if ngt == 0 or not dets: return float("nan")
    dets.sort(key=lambda t: -t[0]); matched = C.defaultdict(set); tp = fp = 0; rec, prec = [], []
    for s, sid, p in dets:
        gts_ = items[sid][1]; best, bj = -1.0, -1
        for j, g in enumerate(gts_):
            if j in matched[sid]: continue
            v = iou(p, g)
            if v > best: best, bj = v, j
        if best >= thr and bj >= 0: matched[sid].add(bj); tp += 1
        else: fp += 1
        rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
    mr = np.concatenate([[0], rec, [1]]); mp = np.concatenate([[0], prec, [0]])
    for i in range(len(mp)-2, -1, -1): mp[i] = max(mp[i], mp[i+1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx+1]-mr[idx])*mp[idx+1]))

frames = sorted({r["frame"] for r in d["raws"]})
P = {a: {r["frame"]: prep(r) for r in d["raws"] if r["arm"] == a} for a in ("energy","density","smallblk")}
rng = np.random.default_rng(7)
CH = 10
blocks = [frames[i:i+CH] for i in range(0, len(frames), CH)]
def boot(a, b, n=200):
    out = []
    for _ in range(n):
        pick = []
        for k in rng.integers(0, len(blocks), len(blocks)):
            pick += blocks[k]
        out.append((ap_prepped([P[a][f] for f in pick]) - ap_prepped([P[b][f] for f in pick]))*100)
    o = np.array(out); return o.mean(), np.percentile(o,2.5), np.percentile(o,97.5), float((o>0).mean())
for a, b in (("density","energy"), ("smallblk","energy")):
    m, lo, hi, p = boot(a, b)
    print(f"{a} - {b}: Δ = {m:+.2f}  95%CI [{lo:+.2f}, {hi:+.2f}]  P(>0) = {p:.1%}")

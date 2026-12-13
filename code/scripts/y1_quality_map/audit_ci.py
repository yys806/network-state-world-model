#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1.0.7 CI 审计：帧级 / 连续块 / jackknife 三种重抽样，检查 +0.901 AP 是否稳定

用法：python audit_ci.py sel_test.pkl
"""
import collections
import pickle
import sys

import numpy as np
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
    dets, ngt = [], 0
    for fr, b, s, g in recs:
        ngt += len(g)
        gp = [poly(c) for c in g]
        for k in range(len(b)):
            dets.append((float(s[k]), fr, poly(b[k]), gp))
    if ngt == 0 or not dets:
        return float("nan")
    dets.sort(key=lambda t: -t[0])
    matched = collections.defaultdict(set)
    tps, fps = [], []
    for sc, fr, dp, gp in dets:
        best, bj = -1.0, -1
        for j, q in enumerate(gp):
            if j in matched[fr]:
                continue
            v = iou(dp, q)
            if v > best:
                best, bj = v, j
        if best >= thr and bj >= 0:
            matched[fr].add(bj); tps.append(1); fps.append(0)
        else:
            tps.append(0); fps.append(1)
    tp = np.cumsum(tps); fp = np.cumsum(fps)
    rec = tp / ngt
    prec = tp / np.maximum(tp + fp, 1)
    mr = np.concatenate([[0], rec, [1]])
    mp = np.concatenate([[0], prec, [0]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))


def main(path):
    raws = pickle.load(open(path, "rb"))
    by = collections.defaultdict(dict)
    for r in raws:
        by[r["arm"]][r["frame"]] = (r["frame"], np.atleast_2d(r["box"]),
                                    np.asarray(r["score"]).reshape(-1), np.atleast_2d(r["gt"]))
    frames = sorted(set(by["G"]) & set(by["L"]))
    print(f"帧 {len(frames)}（{frames[0]}–{frames[-1]}）")

    def dAP(fs):
        return (ap_for([by["L"][f] for f in fs]) - ap_for([by["G"][f] for f in fs])) * 100

    full = dAP(frames)
    print(f"全量 ΔAP = {full:+.3f}")

    rng = np.random.default_rng(20261202)
    # 1) 帧级配对 bootstrap
    d1 = [dAP([frames[i] for i in rng.integers(0, len(frames), len(frames))]) for _ in range(200)]
    print(f"[1] 帧级 bootstrap  : 均值 {np.mean(d1):+.3f}  95%CI [{np.percentile(d1,2.5):+.3f}, {np.percentile(d1,97.5):+.3f}]  中位 {np.median(d1):+.3f}")

    # 2) 连续 10 帧块 bootstrap（尊重时间相关）
    blocks = [frames[i:i + 10] for i in range(0, len(frames), 10)]
    d2 = []
    for _ in range(200):
        pick = rng.integers(0, len(blocks), len(blocks))
        fs = [f for i in pick for f in blocks[i]]
        d2.append(dAP(fs))
    print(f"[2] 连续10帧块 bootstrap: 均值 {np.mean(d2):+.3f}  95%CI [{np.percentile(d2,2.5):+.3f}, {np.percentile(d2,97.5):+.3f}]  中位 {np.median(d2):+.3f}")

    # 3) 留一块 jackknife：看单块影响
    jack = []
    for i in range(len(blocks)):
        fs = [f for j, blk in enumerate(blocks) if j != i for f in blk]
        jack.append(dAP(fs))
    jack = np.array(jack)
    print(f"[3] 留一块 jackknife : 范围 [{jack.min():+.3f}, {jack.max():+.3f}]  标准差 {jack.std():.3f}")

    # 4) 逐块 ΔAP（看是否少数块主导）
    per = []
    for blk in blocks:
        per.append(dAP(blk))
    per = np.array(per)
    order = np.argsort(-np.abs(per))
    print("\n逐块 ΔAP（按绝对值排序，前 5）：")
    for i in order[:5]:
        print(f"   帧 {blocks[i][0]}–{blocks[i][-1]}: {per[i]:+.3f}")
    print(f"   其余块均值 {np.delete(per, order[:5]).mean():+.3f}")

    print("\n结论要点：")
    print(f"  · 全量 {full:+.3f}；块 bootstrap 中位 {np.median(d2):+.3f}")
    print(f"  · 点估计{'落在' if not (np.percentile(d2,2.5) <= full <= np.percentile(d2,97.5)) else '落在'}块 bootstrap 区间{'之外' if not (np.percentile(d2,2.5) <= full <= np.percentile(d2,97.5)) else '之内'}")


if __name__ == "__main__":
    main(sys.argv[1])

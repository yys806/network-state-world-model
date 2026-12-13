#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从原始框 pkl 离线算各臂 AP@0.5（BEV IoU，跨帧重排）

关键：AP 必须按「同一条策略跨帧」算。R30/R60/A 每帧有多次采样，它们是不同策略，
不能混进同一条 PR 曲线（混算会让误报暴涨、AP 塌到 0.1 量级）。
做法：按帧内出现顺序给每次采样编号 i，按 (arm, i) 分组各算一条 AP，再对 i 取均值±标准差。

用法：python ap_from_pkl.py qb20_full.pkl
"""
import collections
import json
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
            if s[k] is None or b[k] is None:
                continue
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
    # 按 (arm, 帧内序号) 分组
    cnt = collections.Counter()
    groups = collections.defaultdict(list)
    for r in raws:
        g = r.get("gt")
        if g is None:
            continue
        fr, arm = r["frame"], r["arm"]
        k = cnt[(arm, fr)]
        cnt[(arm, fr)] += 1
        groups[(arm, k)].append((fr, np.atleast_2d(r["box"]),
                                 np.asarray(r["score"]).reshape(-1), np.atleast_2d(g)))

    out, table = {}, []
    arms_in = sorted({r["arm"] for r in raws}, key=lambda a: (a not in ("EGO",), a))
    for arm in arms_in:
        vals = [ap_for(v) for (a, k), v in sorted(groups.items()) if a == arm and len(v) >= 20]
        vals = [v for v in vals if not np.isnan(v)]
        if not vals:
            continue
        out[arm] = dict(n_policies=len(vals), mean=round(float(np.mean(vals)) * 100, 3),
                        std=round(float(np.std(vals)) * 100, 3))
        table.append((arm, len(vals), np.mean(vals) * 100, np.std(vals) * 100))

    print(f"{'臂':6s} {'策略数':>6s} {'AP@0.5 均值':>12s} {'标准差':>8s}")
    for a, n, m, s in table:
        print(f"{a:6s} {n:6d} {m:12.3f} {s:8.3f}")
    if "G" in out and "FULL" in out:
        g, f = out["G"]["mean"], out["FULL"]["mean"]
        print(f"\nG 与 FULL 缺口: {f - g:.3f} AP")
        for a in ("R30", "R60", "A"):
            if a in out:
                print(f"{a} 相对 G: {out[a]['mean'] - g:+.3f} AP（{(out[a]['mean'] - g) / max(g, 1e-9) * 100:+.1f}%）")
    p = path.rsplit(".", 1)[0] + "_ap.json"
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"结果写入 {p}")


if __name__ == "__main__":
    main(sys.argv[1])

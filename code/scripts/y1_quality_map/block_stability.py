"""用 build3.npz（800 帧逐帧预测/GT）重算 AP，并按 100 帧块做稳定性分析。

先校验：全 800 帧重算的 AP 必须与 pijwm_s3P_build3.json 的 AP50 对上
（FULL_Q8=29.985、S045_k50_Q8=36.124），对不上说明本实现与 opencood 不一致，结果不可用。
"""
import json
import sys

import numpy as np
from shapely.geometry import MultiPoint, Polygon

NPZ = "results/s3_final/pijwm_s3P_build3.npz"
JSON = "results/s3_final/pijwm_s3P_build3.json"
TH = 0.5


def poly(box):
    """(8,3) 角点 → BEV 多边形（凸包，兼容角点顺序差异）"""
    pts = [(float(p[0]), float(p[1])) for p in box]
    h = MultiPoint(pts).convex_hull
    return h if isinstance(h, Polygon) else Polygon(pts)


def frame_stats(pred, score, gt):
    g = np.asarray(gt, dtype=np.float32).reshape(-1, 8, 3)
    g = g[np.abs(g).sum(axis=(1, 2)) > 1e-6]
    p = np.asarray(pred, dtype=np.float32)
    s = np.asarray(score, dtype=np.float32).ravel()
    if p.size == 0 or p.ndim != 3:
        return s, np.zeros(len(s)), np.ones(len(s)), len(g)
    n = min(len(p), len(s))
    p, s = p[:n], s[:n]
    gpolys = [poly(x) for x in g]
    used = [False] * len(gpolys)
    order = np.argsort(-s)
    tp = np.zeros(n)
    fp = np.zeros(n)
    for rank, i in enumerate(order):
        pb = poly(p[i])
        best, bi = 0.0, -1
        for j, gb in enumerate(gpolys):
            if used[j]:
                continue
            inter = pb.intersection(gb).area
            if inter <= 0:
                continue
            iou = inter / (pb.union(gb).area + 1e-9)
            if iou > best:
                best, bi = iou, j
        if best >= TH and bi >= 0:
            used[bi] = True
            tp[rank] = 1
        else:
            fp[rank] = 1
    return s[order], tp, fp, len(gpolys)


def ap_of(frames_stats):
    sc, tp, fp, ng = [], [], [], 0
    for s, t, f, n in frames_stats:
        sc.append(s); tp.append(t); fp.append(f); ng += n
    if ng == 0:
        return 0.0
    sc = np.concatenate(sc); tp = np.concatenate(tp); fp = np.concatenate(fp)
    order = np.argsort(-sc)
    tp = np.cumsum(tp[order]); fp = np.cumsum(fp[order])
    rec = tp / ng
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]) * 100)


def main():
    z = np.load(NPZ)
    arms = sorted({k.split("|")[0] for k in z.keys()})
    frames = sorted({int(k.split("|")[1]) for k in z.keys()})
    print(f"帧 {len(frames)}，臂 {arms}")

    per = {}
    for a in arms:
        per[a] = [frame_stats(z[f"{a}|{i}|pred"], z[f"{a}|{i}|score"], z[f"{a}|{i}|gt"])
                  for i in frames]

    ref = json.load(open(JSON, encoding="utf-8"))["arms"]
    print("\n=== 校验（全 800 帧重算 vs 记录值）")
    for a in arms:
        got = ap_of(per[a])
        want = ref[a]["AP50"]
        print(f"  {a:14s} 重算 {got:6.2f}  记录 {want:6.2f}  差 {got - want:+.3f}")

    print("\n=== 按 100 帧块（0–99, 100–199, …, 700–799）")
    blocks = [list(range(b, b + 100)) for b in range(0, 800, 100)]
    rows = []
    for bi, pos in enumerate(blocks):
        vals = {a: ap_of([per[a][i] for i in pos]) for a in arms}
        d = vals[arms[1]] - vals[arms[0]]
        rows.append((bi, vals, d))
        print(f"  块{bi} [{pos[0]:3d}-{pos[-1]:3d}] "
              + "  ".join(f"{a}={vals[a]:5.2f}" for a in arms) + f"  Δ={d:+.2f}")

    ds = np.array([r[2] for r in rows])
    print(f"\nΔ 均值 {ds.mean():+.2f}，块间标准差 {ds.std(ddof=1):.2f}，"
          f"最小 {ds.min():+.2f}，最大 {ds.max():+.2f}，正号块数 {(ds > 0).sum()}/8")


if __name__ == "__main__":
    main()

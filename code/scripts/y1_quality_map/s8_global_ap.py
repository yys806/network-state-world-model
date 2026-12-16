# -*- coding: utf-8 -*-
"""S8 诊断：全局按分数排序的 AP（消除帧序依赖），与官方帧序累加口径对比。"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json

import numpy as np
from shapely.geometry import Polygon

NPZ = str(_repo / "code/artifacts/experiments/legacy-replay/results/s8/two_arms_frames.npz")
ARMS = ("D_f32", "VRD_f32")
THS = (0.3, 0.5, 0.7)


def poly_pred(b):
    b = np.asarray(b).reshape(-1, 3)
    p = Polygon(b[:4, :2])
    return p if p.is_valid else p.convex_hull


def poly_gt(c):
    p = Polygon(np.asarray(c).reshape(-1, 3)[:, :2])
    return p if p.is_valid else p.convex_hull


def iou(a, b):
    inter = a.intersection(b).area
    return 0.0 if inter <= 0 else inter / (a.area + b.area - inter)


def voc_ap(rec, prec):
    rec = [0.0] + list(rec) + [1.0]
    prec = [0.0] + list(prec) + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)) if rec[i] != rec[i - 1])


def main():
    z = np.load(NPZ, allow_pickle=True)
    n = len(z["frames"])
    out = {}
    for a in ARMS:
        preds = z[f"{a}_preds"]
        scores = z[f"{a}_scores"]
        gts = z[f"{a}_gt"]
        gt_polys = [[poly_gt(g) for g in np.asarray(gt)] for gt in gts]
        total_gt = sum(len(g) for g in gt_polys)
        dets = []
        for i in range(n):
            s = np.asarray(scores[i]).reshape(-1)
            p = preds[i]
            for k in range(len(s)):
                dets.append((float(s[k]), i, k))
        dets.sort(key=lambda x: -x[0])
        res = {}
        for th in THS:
            remain = [list(g) for g in gt_polys]
            tp, fp = [], []
            for sc, i, k in dets:
                if not remain[i]:
                    fp.append(1); tp.append(0); continue
                pl = poly_pred(preds[i][k])
                ious = [iou(pl, g) for g in remain[i]]
                j = int(np.argmax(ious))
                if ious[j] < th:
                    fp.append(1); tp.append(0)
                else:
                    fp.append(0); tp.append(1); remain[i].pop(j)
            c = 0
            for i2, v in enumerate(fp):
                fp[i2] += c; c += v
            c = 0
            for i2, v in enumerate(tp):
                tp[i2] += c; c += v
            rec = [t / max(1, total_gt) for t in tp]
            prec = [t / (f + t) for t, f in zip(tp, fp)]
            res[f"AP{int(th*100)}"] = round(100 * voc_ap(rec, prec), 3)
        out[a] = res
        print(a, res, flush=True)
    out["delta_AP50"] = round(out["D_f32"]["AP50"] - out["VRD_f32"]["AP50"], 3)
    out["delta_AP70"] = round(out["D_f32"]["AP70"] - out["VRD_f32"]["AP70"], 3)
    print("delta", out["delta_AP50"], out["delta_AP70"])
    with open(str(_repo / "code/artifacts/experiments/legacy-replay/results/s8/global_ap.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

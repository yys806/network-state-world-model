# -*- coding: utf-8 -*-
"""S7.4 离线诊断：用落盘的逐帧 preds/scores/gt 复算 AP，验证与云端一致，
并给 ΔAP@0.7 的 20 帧块配对区间 + TP/FP/召回计数。

preds: (N,7) = [x,y,z,h,w,l,yaw]（OpenCOOD 约定）
gt:    (M,8,3) 8 个角点
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from shapely.geometry import Polygon

NPZ = str(_repo / "code/artifacts/experiments/legacy-replay/results/s74/two_arms_frames.npz")
ARMS = ("D_f32", "VRD_f32")
THS = (0.3, 0.5, 0.7)


def pred_poly(b):
    """pred 落盘也是 (8,3) 角点，取底面 4 点（前 4 或后 4 同 xy）。"""
    b = np.asarray(b).reshape(-1, 3)
    p = Polygon(b[:4, :2])
    if not p.is_valid:
        p = p.convex_hull
    return p


def gt_poly(corners):
    p = Polygon(np.asarray(corners)[:, :2])
    if not p.is_valid:
        p = p.convex_hull
    return p


def iou(a, b):
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    return inter / (a.area + b.area - inter)


def voc_ap(rec, prec):
    rec = [0.0] + list(rec) + [1.0]
    prec = [0.0] + list(prec) + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)) if rec[i] != rec[i - 1])


def ap_of(tps, fps, gts):
    if gts == 0 or not tps:
        return 0.0
    tp = list(tps); fp = list(fps)
    c = 0
    for i, v in enumerate(fp):
        fp[i] += c; c += v
    c = 0
    for i, v in enumerate(tp):
        tp[i] += c; c += v
    return voc_ap([t / gts for t in tp], [t / (f + t) for t, f in zip(tp, fp)])


def frame_tp_fp(preds, scores, gt_corners, th):
    tp, fp = [], []
    if preds is None or len(preds) == 0:
        return tp, fp
    gt_polys = [gt_poly(g) for g in gt_corners]
    order = np.argsort(-np.asarray(scores))
    for i in order:
        p = pred_poly(preds[i])
        if not gt_polys:
            fp.append(1); tp.append(0); continue
        ious = [iou(p, g) for g in gt_polys]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1); gt_polys.pop(j)
    return tp, fp


def main():
    z = np.load(NPZ, allow_pickle=True)
    data = {}
    for a in ARMS:
        preds = z[f"{a}_preds"]; scores = z[f"{a}_scores"]; gts = z[f"{a}_gt"]
        data[a] = {"preds": preds, "scores": scores, "gts": gts}
    n = len(data["D_f32"]["preds"])
    print("frames", n)
    print("sample pred", data["D_f32"]["preds"][0][:1])
    print("sample gt corners", np.asarray(data["D_f32"]["gts"][0])[0][:2] if len(data["D_f32"]["gts"][0]) else None)

    rec = {a: {th: {"tp": [], "fp": []} for th in THS} for a in ARMS}
    gts = {a: [] for a in ARMS}
    for i in range(n):
        for a in ARMS:
            g = np.asarray(data[a]["gts"][i])
            gts[a].append(len(g))
            for th in THS:
                tp, fp = frame_tp_fp(data[a]["preds"][i], data[a]["scores"][i], g, th)
                rec[a][th]["tp"].append(tp); rec[a][th]["fp"].append(fp)

    res = {}
    for a in ARMS:
        res[a] = {}
        for th in THS:
            tps = [t for f in rec[a][th]["tp"] for t in f]
            fps = [f for fr in rec[a][th]["fp"] for f in fr]
            res[a][f"AP{int(th*100)}"] = round(100 * ap_of(tps, fps, sum(gts[a])), 3)
            res[a][f"TP{int(th*100)}"] = int(sum(tps))
            res[a][f"FP{int(th*100)}"] = int(sum(fps))
    print(json.dumps(res, indent=1))

    rng = np.random.default_rng(20261210)

    def ap_sub(a, th, idxs):
        tps = [t for i in idxs for t in rec[a][th]["tp"][i]]
        fps = [f for i in idxs for f in rec[a][th]["fp"][i]]
        return ap_of(tps, fps, sum(gts[a][i] for i in idxs))

    boot = {}
    for th in THS:
        deltas = []
        for _ in range(2000):
            pick = rng.integers(0, 10, 10)
            idxs = sorted(i for b in pick for i in range(b * 20, (b + 1) * 20))
            deltas.append(ap_sub("D_f32", th, idxs) - ap_sub("VRD_f32", th, idxs))
        arr = 100 * np.array(deltas)
        boot[f"AP{int(th*100)}"] = {
            "mean": round(float(arr.mean()), 3),
            "ci95": [round(float(np.percentile(arr, 2.5)), 3), round(float(np.percentile(arr, 97.5)), 3)],
            "p_gt0": round(float((arr > 0).mean()), 4),
        }
    print("bootstrap", json.dumps(boot, indent=1))
    with open(str(_repo / "code/artifacts/experiments/legacy-replay/results/s74/offline_diag.json"), "w", encoding="utf-8") as f:
        json.dump({"arms": res, "bootstrap20": boot}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

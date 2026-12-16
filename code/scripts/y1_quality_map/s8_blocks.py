# -*- coding: utf-8 -*-
"""S8 分块汇总（离线，只用落盘的 tp/fp/gt）。"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json

import importlib.util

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


def frame_tp_fp(preds, scores, gt, th):
    tp, fp = [], []
    if preds is None or len(preds) == 0:
        return tp, fp
    gp = [poly_gt(g) for g in np.asarray(gt)]
    for i in np.argsort(-np.asarray(scores)):
        p = poly_pred(preds[i])
        if not gp:
            fp.append(1); tp.append(0); continue
        ious = [iou(p, g) for g in gp]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1); gp.pop(j)
    return tp, fp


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


def main():
    z = np.load(NPZ, allow_pickle=True)
    frames = z["frames"]
    n = len(frames)
    tp = {a: [] for a in ARMS}
    fp = {a: [] for a in ARMS}
    gt = {a: [int(len(g)) for g in z[f"{a}_gt"]] for a in ARMS}
    for i in range(n):
        for a in ARMS:
            row_tp, row_fp = [], []
            for k, th in enumerate(THS):
                t_, f_ = frame_tp_fp(z[f"{a}_preds"][i], z[f"{a}_scores"][i], z[f"{a}_gt"][i], th)
                row_tp.append(t_); row_fp.append(f_)
            tp[a].append(row_tp); fp[a].append(row_fp)
    print("frames", n)

    def ap_at(a, k, idxs):
        tps = [t for i in idxs for t in tp[a][i][k]]
        fps = [f for i in idxs for f in fp[a][i][k]]
        g = int(sum(gt[a][i] for i in idxs))
        return 100 * ap_of(tps, fps, g)

    rows = []
    for b in range(0, n, 20):
        idxs = list(range(b, min(b + 20, n)))
        r = {"block": b // 20, "frames": [int(frames[idxs[0]]), int(frames[idxs[-1]])], "n": len(idxs)}
        for k, th in enumerate(THS):
            r[f"D_AP{int(th*100)}"] = round(ap_at("D_f32", k, idxs), 2)
            r[f"VRD_AP{int(th*100)}"] = round(ap_at("VRD_f32", k, idxs), 2)
        r["delta50"] = round(r["D_AP50"] - r["VRD_AP50"], 2)
        r["delta70"] = round(r["D_AP70"] - r["VRD_AP70"], 2)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))

    d = np.array([r["delta50"] for r in rows])
    print("\n块 delta50:", d.round(2).tolist(), "mean %.2f  正/负 = %d/%d" % (d.mean(), (d > 0).sum(), (d <= 0).sum()))
    with open(str(_repo / "code/artifacts/experiments/legacy-replay/results/s8/blocks.json"), "w", encoding="utf-8") as f:
        json.dump({"blocks": rows, "mean_delta50": round(float(d.mean()), 3),
                   "pos": int((d > 0).sum()), "neg": int((d <= 0).sum())}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

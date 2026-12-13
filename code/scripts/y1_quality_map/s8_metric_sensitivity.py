# -*- coding: utf-8 -*-
"""口径敏感性（2.0.9）：同一批逐帧 tp/fp，只改“拼接顺序”与“排序方式”，看 ΔAP 是否稳定。

用法：python s8_metric_sensitivity.py <npz> [out.json]
方法：
  1) frame-order：按帧号顺序拼接 tp/fp（OpenCOOD 默认）；
  2) reversed：帧序倒置；
  3) perm×20：随机打乱帧序，报 Δ 的范围与均值；
  4) global：所有检测跨帧按分数全局排序后贪心匹配（标准 AP）。
"""
import json
import sys

import numpy as np
from shapely.geometry import Polygon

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


def ap_from_flags(tps, fps, gts):
    tp = list(tps); fp = list(fps)
    if gts == 0 or not tp:
        return 0.0
    c = 0
    for i, v in enumerate(fp):
        fp[i] += c; c += v
    c = 0
    for i, v in enumerate(tp):
        tp[i] += c; c += v
    return 100 * voc_ap([t / gts for t in tp], [t / (f + t) for t, f in zip(tp, fp)])


def frame_tp_fp(preds, scores, gt, th):
    tp, fp, sc = [], [], []
    if preds is None or len(preds) == 0:
        return tp, fp, sc
    gp = [poly_gt(g) for g in np.asarray(gt)]
    sarr = np.asarray(scores).reshape(-1)
    for i in np.argsort(-sarr):
        sc.append(float(sarr[i]))
        p = poly_pred(preds[i])
        if not gp:
            fp.append(1); tp.append(0); continue
        ious = [iou(p, g) for g in gp]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1); gp.pop(j)
    return tp, fp, sc


def global_tp_fp(preds_list, scores_list, gts_list, th):
    gp = [[poly_gt(g) for g in np.asarray(t)] for t in gts_list]
    total_gt = int(sum(len(x) for x in gp))
    dets = []
    for i, s in enumerate(scores_list):
        for k, sc in enumerate(np.asarray(s).reshape(-1)):
            dets.append((float(sc), i, k))
    dets.sort(key=lambda x: -x[0])
    tp, fp = [], []
    for sc, i, k in dets:
        if not gp[i]:
            fp.append(1); tp.append(0); continue
        p = poly_pred(preds_list[i][k])
        ious = [iou(p, g) for g in gp[i]]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1); gp[i].pop(j)
    return tp, fp, total_gt


def main():
    npz = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    z = np.load(npz, allow_pickle=True)
    n = len(z["D_f32_preds"])
    frames = list(range(n))

    per = {a: {} for a in ARMS}
    gt_n = {}
    for a in ARMS:
        gts = z[f"{a}_gt"]
        gt_n[a] = [int(len(g)) for g in gts]
        for th in THS:
            per[a][th] = [frame_tp_fp(z[f"{a}_preds"][i], z[f"{a}_scores"][i], gts[i], th) for i in range(n)]

    def ap_order(a, th, order):
        tps = [t for i in order for t in per[a][th][i][0]]
        fps = [f for i in order for f in per[a][th][i][1]]
        return ap_from_flags(tps, fps, sum(gt_n[a]))

    rng = np.random.default_rng(20261210)
    out = {"npz": npz, "n_frames": n, "methods": {}}
    for th in THS:
        d = {}
        d["frame_order"] = {a: round(ap_order(a, th, frames), 3) for a in ARMS}
        d["reversed"] = {a: round(ap_order(a, th, frames[::-1]), 3) for a in ARMS}
        perms = []
        for _ in range(20):
            o = frames.copy()
            rng.shuffle(o)
            perms.append(ap_order("D_f32", th, o) - ap_order("VRD_f32", th, o))
        d["perm20"] = {"min": round(float(min(perms)), 3), "max": round(float(max(perms)), 3),
                       "mean": round(float(np.mean(perms)), 3)}
        og = {}
        for a in ARMS:
            ent = []
            for i in frames:
                tp_i, fp_i, sc_i = per[a][th][i]
                for k in range(len(tp_i)):
                    ent.append((sc_i[k], tp_i[k], fp_i[k]))
            ent.sort(key=lambda x: -x[0])
            og[a] = round(ap_from_flags([e[1] for e in ent], [e[2] for e in ent], sum(gt_n[a])), 3)
        d["official_global"] = og
        d["delta_official_global"] = round(og["D_f32"] - og["VRD_f32"], 3)
        g = {}
        for a in ARMS:
            tps, fps, gts = global_tp_fp(z[f"{a}_preds"], z[f"{a}_scores"], z[f"{a}_gt"], th)
            g[a] = round(ap_from_flags(tps, fps, gts), 3)
        d["global"] = g
        d["delta_frame_order"] = round(d["frame_order"]["D_f32"] - d["frame_order"]["VRD_f32"], 3)
        d["delta_reversed"] = round(d["reversed"]["D_f32"] - d["reversed"]["VRD_f32"], 3)
        d["delta_global"] = round(g["D_f32"] - g["VRD_f32"], 3)
        out["methods"][f"AP{int(th*100)}"] = d
        print(f"AP{int(th*100)}", json.dumps({k: d[k] for k in ("delta_frame_order", "delta_reversed", "perm20", "delta_global")}, ensure_ascii=False))

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

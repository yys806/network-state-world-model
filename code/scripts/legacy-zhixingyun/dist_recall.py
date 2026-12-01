#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1：距离分层召回率 —— 证明前段 AP 低是目标距离构成不同，不是检测器退化。

做法：对每个 GT 框，看同帧里有没有预测框与它 IoU>=0.5；按 GT 距离分档统计召回。
输入是 diag_dump_frames.py 落盘的逐帧 JSON，纯 CPU，不占 GPU。
"""
import argparse
import json

import numpy as np


def corners_to_bev(b):
    """(8,3) 角点 → BEV 轴对齐矩形 (x1,y1,x2,y2)。"""
    x1, y1 = float(b[:, 0].min()), float(b[:, 1].min())
    x2, y2 = float(b[:, 0].max()), float(b[:, 1].max())
    return x1, y1, x2, y2


def iou_bev(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def center_dist(b):
    c = b.mean(axis=0)
    return float(np.linalg.norm(c[:2]))


def seg_recall(recs, thresh=0.5, bins=(0, 30, 50, 80, 1e9)):
    hit = np.zeros(len(bins) - 1)
    tot = np.zeros(len(bins) - 1)
    for r in recs:
        gts = r["gt_box"]
        if not gts:
            continue
        preds = [corners_to_bev(np.asarray(p)) for p in (r["pred_box"] or [])]
        for g in gts:
            ga = np.asarray(g)
            gi = corners_to_bev(ga)
            d = center_dist(ga)
            bi = int(np.searchsorted(bins, d, side="right") - 1)
            bi = min(max(bi, 0), len(bins) - 2)
            tot[bi] += 1
            if any(iou_bev(gi, p) >= thresh for p in preds):
                hit[bi] += 1
    return hit, tot


def show(name, recs, bins=(0, 30, 50, 80, 1e9)):
    hit, tot = seg_recall(recs, 0.5, bins)
    parts = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        tag = f"{int(lo)}-{int(hi)}m" if hi < 1e9 else f"{int(lo)}m+"
        r = hit[i] / tot[i] * 100 if tot[i] else float("nan")
        parts.append(f"{tag} {r:5.1f}%({int(tot[i])})")
    allr = hit.sum() / tot.sum() * 100 if tot.sum() else float("nan")
    print(f"  {name:14s} 总召回 {allr:5.1f}%   " + "  ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/root/ckpt/diag_full_1223.json")
    args = ap.parse_args()
    recs = json.load(open(args.dump))["records"]
    N = len(recs)
    print("IoU>=0.5 的检测级召回（不设分数阈值，只问'有没有框对上'）\n")
    show("全量", recs)
    print()
    for lo, hi in [(0, 300), (300, 600), (600, 900), (900, N)]:
        show(f"[{lo}:{hi})", recs[lo:min(hi, N)])


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1：从逐帧落盘里统计 GT 的距离/尺寸分层，验证「前段目标少且远」这个解释。

输出：按帧段统计 GT 框到 ego 原点（BEV 网格中心附近）的径向距离分档数量，
以及车长中位数——用来说明前段为什么难。
"""
import argparse
import json

import numpy as np


def boxes_center_dist(gt):
    """gt: list of (8,3) 角点。返回每个框的中心 xy 距离与长边。"""
    if not gt:
        return np.zeros(0), np.zeros(0)
    a = np.asarray(gt, dtype=np.float64)          # (N,8,3)
    c = a.mean(axis=1)                            # (N,3)
    d = np.linalg.norm(c[:, :2], axis=1)
    ext = a.max(axis=1) - a.min(axis=1)           # (N,3)
    size = np.max(ext[:, :2], axis=1)
    return d, size


def seg_stats(recs, name, bins=(0, 30, 50, 80, 1e9)):
    ds, ss = [], []
    for r in recs:
        d, s = boxes_center_dist(r["gt_box"])
        if d.size:
            ds.append(d)
            ss.append(s)
    if not ds:
        print(f"  {name}: 无 GT")
        return
    d = np.concatenate(ds)
    s = np.concatenate(ss)
    n = len(recs)
    print(f"  {name}  ({n} 帧, GT {d.size} 框, {d.size/n:.2f} 框/帧)")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d < hi)
        tag = f"{int(lo)}-{int(hi)}m" if hi < 1e9 else f"{int(lo)}m+"
        print(f"      {tag:>10}: {m.sum():5d} 框 ({m.sum()/d.size*100:5.1f}%)  "
              f"每帧 {m.sum()/n:5.2f}")
    print(f"      距离 中位 {np.median(d):.1f}m  均值 {d.mean():.1f}m  "
          f"90分位 {np.percentile(d,90):.1f}m")
    print(f"      车长 中位 {np.median(s):.2f}m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/root/ckpt/diag_full_1223.json")
    args = ap.parse_args()
    recs = json.load(open(args.dump))["records"]
    N = len(recs)
    print(f"载入 {N} 帧\n")
    print("=== 全量 ===")
    seg_stats(recs, "全量")
    print("\n=== 四段 ===")
    for lo, hi in [(0, 300), (300, 600), (600, 900), (900, N)]:
        seg_stats(recs[lo:min(hi, N)], f"[{lo}:{hi})")


if __name__ == "__main__":
    main()
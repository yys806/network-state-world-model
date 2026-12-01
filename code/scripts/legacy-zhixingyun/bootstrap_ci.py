#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1：与官方同口径的配对 bootstrap 置信区间 + TP/FP 分解。

⚠️ 官方 AP 的口径（2026-11-28 读源码确认，极易搞错）：
`eval_utils.calculate_ap` **不按分数全局排序**。它把每帧的 tp/fp 按「帧顺序」首尾相接，
每帧内部已由 `caluclate_tp_fp` 按分数降序排过，然后对这条拼接序列直接累加。
所以这是「逐帧排序 + 按帧拼接」的曲线，与「全局按分数排序」差别很大
（实测同一份数据 37.84 vs 41.05，差 3.2 分，且策略越好差越大）。

本脚本用 numpy 复刻这条逻辑，并在全量上自检：必须与官方评测吻合，否则区间不可信。

配对 bootstrap：按**连续帧块**重采样（相邻帧高度相关，单帧重采样会低估不确定性），
每块内两策略取同一批帧，保持配对；每次重采样后重算整套 AP。
"""
import argparse
import json

import numpy as np


def voc_ap(rec, prec):
    """复刻官方 voc_ap（单调化后的面积）。"""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_of(records, th):
    """records: 按帧顺序排列的逐帧记录。复刻 calculate_ap 的累加顺序。"""
    fps, tps, gt = [], [], 0
    for r in records:
        d = r[th]
        tps.extend(d["tp"])
        fps.extend(d["fp"])
        gt += d["gt"]
    if gt == 0 or not tps:
        return float("nan")
    fp = np.cumsum(np.asarray(fps, dtype=np.float64))
    tp = np.cumsum(np.asarray(tps, dtype=np.float64))
    rec = tp / gt
    prec = tp / np.maximum(fp + tp, 1e-9)
    return voc_ap(rec, prec) * 100


def decompose(records, th):
    tp = sum(sum(r[th]["tp"]) for r in records)
    fp = sum(sum(r[th]["fp"]) for r in records)
    gt = sum(r[th]["gt"] for r in records)
    n = len(records)
    return {"tp": tp, "fp": fp, "gt": gt, "frames": n,
            "boxes_per_frame": (tp + fp) / n if n else float("nan"),
            "recall": tp / gt * 100 if gt else float("nan"),
            "precision": tp / (tp + fp) * 100 if tp + fp else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--a", default="l2:0.3")
    ap.add_argument("--b", default="full")
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default="", help="参考 json（curve_*.json），用来自检绝对 AP")
    args = ap.parse_args()

    d = json.load(open(args.dump))
    pf = d["per_frame"]
    pols = list(pf)
    n = len(pf[pols[0]])
    print(f"载入 {args.dump}：{n} 帧，策略 {pols}\n")

    print("=== 自检：本脚本 AP 必须与官方评测吻合 ===")
    ref = json.load(open(args.ref))["results"] if args.ref else {}
    for p in pols:
        a = ap_of(pf[p], "0.5")
        r = ref.get(p, {}).get("AP50")
        tag = f"  官方 {r:.4f}  差 {a - r:+.4f}" if r is not None else "  （无参考值）"
        print(f"  {p:<18} 本脚本 {a:7.4f}{tag}")
    print()

    print("=== TP/FP 分解（IoU 0.5）===")
    print(f"{'策略':<18}{'框/帧':>8}{'TP':>7}{'FP':>7}{'GT':>7}{'Recall%':>9}{'Prec%':>8}")
    for p in pols:
        s = decompose(pf[p], "0.5")
        print(f"{p:<18}{s['boxes_per_frame']:>8.2f}{s['tp']:>7}{s['fp']:>7}{s['gt']:>7}"
              f"{s['recall']:>9.2f}{s['precision']:>8.2f}")

    print(f"\n=== 配对 bootstrap（连续 {args.block} 帧一块，{args.n} 次）===")
    nb = n // args.block
    blocks = [list(range(i * args.block, (i + 1) * args.block)) for i in range(nb)]
    print(f"共 {nb} 块（末尾 {n - nb * args.block} 帧丢弃）")
    rng = np.random.default_rng(args.seed)

    for th in ("0.3", "0.5", "0.7"):
        a_all, b_all = ap_of(pf[args.a], th), ap_of(pf[args.b], th)
        diffs = np.empty(args.n)
        for k in range(args.n):
            pick = rng.integers(0, nb, nb)
            idx = [i for bi in pick for i in blocks[bi]]
            diffs[k] = (ap_of([pf[args.a][i] for i in idx], th)
                        - ap_of([pf[args.b][i] for i in idx], th))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        sig = "显著" if (lo > 0 or hi < 0) else "不显著（跨 0）"
        print(f"  @{th}: {args.a} {a_all:6.2f} vs {args.b} {b_all:6.2f}   "
              f"Δ {a_all - b_all:+6.2f}   CI [{lo:+.2f}, {hi:+.2f}]   {sig}")


if __name__ == "__main__":
    main()
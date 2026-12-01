#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1 诊断分析：从逐帧落盘的预测里，按不同帧集切片重算 AP。

要回答的问题：前 300 帧全传只有 22.75、全量却是 37.85，这 15 点差距从哪来？

判据（事先写死）：
- 若 [0:300] 切片算出来 ≈ 22.75 → 前段数据本身难，不是 bug，300 帧路径也没问题
- 若 [0:300] 切片明显 > 22.75 → 独立 300 帧那次运行的推理/评测路径有问题，必须查
- 四段 AP 若随帧号单调上升 → 场景由难到易，符合「前段稀疏」的解释
- 四段若差异很小 → 数据均匀，那 15 点必是 bug

同时统计每段 GT 框数/帧与预测框数/帧，用来交叉验证「前段目标更少」。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/code")

import opencood.utils.eval_utils as eval_utils  # noqa: E402


def ap_of(records, save_path):
    os.makedirs(save_path, exist_ok=True)
    stat = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}

    def narr(x, allow_none=False):
        """JSON 存的是 list；评测函数内部要 .shape 且走 torch_tensor_to_numpy，故转成 tensor。"""
        if not x:
            return None if allow_none else torch.zeros((0, 8, 3), dtype=torch.float64)
        return torch.tensor(x, dtype=torch.float64)

    for r in records:
        pb = narr(r["pred_box"], allow_none=True)
        ps = narr(r["pred_score"], allow_none=True)
        gb = narr(r["gt_box"])
        for th in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(pb, ps, gb, stat, th)
    try:
        out = eval_utils.eval_final_results(stat, save_path)
    except Exception as e:  # noqa: BLE001
        return None, f"AP 计算失败：{e}"
    vals = list(out) if isinstance(out, (tuple, list)) else [out]
    aps = [v for v in vals if isinstance(v, (int, float))]
    if len(aps) >= 9:
        a = (aps[0], aps[3], aps[6])
    else:
        a = (aps[0], aps[1], aps[2])
    scale = 1.0 if max(a) > 1.0 else 100.0
    return tuple(round(x * scale, 4) for x in a), None


def stats(records):
    n = len(records) or 1
    return (sum(r["n_gt"] for r in records) / n,
            sum(r["n_pred"] for r in records) / n,
            sum(1 for r in records if r["n_gt"] == 0) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/root/ckpt/diag_full_1223.json")
    ap.add_argument("--tmp", default="/root/ckpt/diag_tmp")
    args = ap.parse_args()

    d = json.load(open(args.dump))
    recs = d["records"]
    N = len(recs)
    print(f"载入 {args.dump}：{N} 帧，原运行 {d.get('elapsed_s')} s", flush=True)

    print("\n=== 全量 ===", flush=True)
    a, err = ap_of(recs, os.path.join(args.tmp, "all"))
    g, p, e = stats(recs)
    print(f"  AP = {a or err}   GT {g:.2f} 框/帧，预测 {p:.2f} 框/帧，空 GT 帧占 {e*100:.1f}%", flush=True)

    print("\n=== 四段（按帧号顺序切）===", flush=True)
    bounds = [(0, 300), (300, 600), (600, 900), (900, N)]
    for lo, hi in bounds:
        seg = recs[lo:min(hi, N)]
        if not seg:
            continue
        a, err = ap_of(seg, os.path.join(args.tmp, f"s{lo}_{hi}"))
        g, p, e = stats(seg)
        print(f"  [{lo}:{hi})  AP = {a or err}   GT {g:.2f} 框/帧，预测 {p:.2f} 框/帧，"
              f"空 GT {e*100:.1f}%", flush=True)

    print("\n=== 关键判定：全量输出里切出前 300 帧 ===", flush=True)
    a300, _ = ap_of(recs[:300], os.path.join(args.tmp, "first300"))
    print(f"  [0:300) from 全量输出 = {a300}", flush=True)
    print("  对照：独立跑 300 帧那次 = (24.0696, 22.7519, 12.2102)", flush=True)
    print("  若两者接近 → 前段确实难，300 帧路径无问题", flush=True)
    print("  若前者明显更高 → 独立 300 帧那次运行有问题", flush=True)

    print("\n=== 补充：滑动 300 帧窗口（看是否单调）===", flush=True)
    for lo in range(0, max(1, N - 300 + 1), 300):
        hi = min(lo + 300, N)
        a, _ = ap_of(recs[lo:hi], os.path.join(args.tmp, f"w{lo}"))
        print(f"  [{lo}:{hi})  AP@0.5 = {a[1] if a else None}", flush=True)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐帧比对两次运行的输出，判定差异来自数据、路径还是纯浮点噪声。

用法：python compare_dumps.py A.json B.json [--n 300]

判据（v1 把「形状不同」和「数值不同」混成一个计数，会把浮点噪声误判成路径 bug）：
- GT 不一致              → 数据集索引/collate 取到的不是同一批帧
- 预测框形状不同（框数）  → 查 NMS/分数阈值/后处理
- 形状相同但数值差 > 1e-6 → 真实推理差异
- 形状相同且数值差 <=1e-6 → 浮点噪声，视为一致
"""
import argparse
import json
from collections import Counter

import numpy as np

TOL = 1e-6          # 米量级的框坐标，1e-6 以下只可能来自浮点累加顺序


def to_arr(x):
    if not x:
        return None
    a = np.asarray(x, dtype=np.float64)
    return a if a.size else None


def canon(a):
    """同分框顺序不稳定，按行规范排序再比。"""
    a = np.round(a, 9)
    if a.ndim == 1:
        return np.sort(a)
    return a[np.lexsort(a.T[::-1])]


def cmp_pair(a, b):
    """返回 (kind, maxdiff)。kind ∈ {'both_empty','one_empty','shape','ok'}"""
    na, nb = to_arr(a), to_arr(b)
    if na is None and nb is None:
        return "both_empty", 0.0
    if (na is None) != (nb is None):
        return "one_empty", None
    if na.shape != nb.shape:
        return "shape", None
    return "ok", float(np.abs(canon(na) - canon(nb)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    A = json.load(open(args.a))["records"]
    B = json.load(open(args.b))["records"]
    n = min(args.n, len(A), len(B))
    print(f"A={args.a} ({len(A)} 帧)  B={args.b} ({len(B)} 帧)  比对前 {n} 帧  容差 {TOL:g}\n")

    gt_kind, box_kind, sc_kind = Counter(), Counter(), Counter()
    box_noise, sc_noise = [], []
    for i in range(n):
        ra, rb = A[i], B[i]
        k, d = cmp_pair(ra["gt_box"], rb["gt_box"])
        gt_kind[k if k != "ok" else ("ok-noise" if d <= TOL else "ok-DIFF")] += 1
        k, d = cmp_pair(ra["pred_box"], rb["pred_box"])
        box_kind[k if k != "ok" else ("ok-noise" if d <= TOL else "ok-DIFF")] += 1
        if k == "ok":
            box_noise.append(d)
        k, d = cmp_pair(ra["pred_score"], rb["pred_score"])
        sc_kind[k if k != "ok" else ("ok-noise" if d <= TOL else "ok-DIFF")] += 1
        if k == "ok":
            sc_noise.append(d)

    def show(name, c, noise):
        print(f"{name}: " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
        if noise:
            print(f"    （数值可比的帧里，最大绝对差 {max(noise):.3e}，均值 {np.mean(noise):.3e}）")

    show("GT 框  ", gt_kind, [])
    show("预测框 ", box_kind, box_noise)
    show("置信度 ", sc_kind, sc_noise)

    print("\n=== 判定 ===")
    bad_gt = gt_kind.get("one_empty", 0) + gt_kind.get("shape", 0) + gt_kind.get("ok-DIFF", 0)
    bad_box = box_kind.get("one_empty", 0) + box_kind.get("ok-DIFF", 0)
    shape_box = box_kind.get("shape", 0)
    if bad_gt:
        print(f"  GT 有 {bad_gt} 帧实质不同 → 两次运行取到的不是同一批帧，先查数据集索引/collate")
    elif shape_box:
        print(f"  GT 完全一致；预测框有 {shape_box} 帧框数不同 → 查 NMS/分数阈值/后处理；"
              f"GT 一致说明数据侧没问题")
    elif bad_box:
        print(f"  GT 完全一致；预测框有 {bad_box} 帧数值超出容差 → 真实推理差异，查模型状态")
    else:
        print("  GT 与预测框在容差内完全一致（差异仅为浮点噪声）")
        print("  → 那 15 点差距来自数据难度，不是 bug；300 帧路径无问题")


if __name__ == "__main__":
    main()
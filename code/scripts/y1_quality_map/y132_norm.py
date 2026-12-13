#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.0 / Y1.5.1：块特征的「帧内分位」归一化。

## 为什么需要

场景 A（上午）与场景 B（前夜）的块特征量纲差异极大（`3.1.9` 实测）：

| 特征 | A 中位 | B 中位 | B/A |
|---|---:|---:|---:|
| 点数 | 31 | 87 | 2.81x |
| 高度跨度 | 1.97 m | 0.89 m | 0.45x |
| 能量 | 0.3166 | 0.4348 | 1.37x |
| 高于地面占比 | 0.31 | 0.17 | 0.55x |
| 字节 | 3317 | 3317.5 | 1.00x （不漂） |
| 密度 | 1.00 | 1.00 | 1.00x （不漂） |

模型在 A 学到「点数越多分越高」，到 B 遇到 2.8 倍点数就外推。

## 做法

把**漂移的**特征换成「该帧内的百分位排名」（0-1）：
- 点云特征 0/1/2（点数、高度跨度、高于地面占比）：种群 = 该帧 FEATS 里全部非空块（跨三源，约 130 个）
- 能量：种群 = 该帧所有已抽到子集里的块能量

**密度（索引 3）不归一化**（实测不漂）；字节、空间行、空间列保持原值。

## 纪律

**只用该帧自己的块属性，不看标签（soft_f1）**。归一化函数在训练集和测试集上用同一套逻辑各自计算。
"""
import bisect
from collections import defaultdict

import numpy as np

NORM_PC_IDX = (0, 1, 2)   # 点数 / 高度跨度 / 高于地面占比


def _pct_map(vals):
    """一组数值 → 百分位函数（0-1），并列取平均位。"""
    arr = np.sort(np.asarray(vals, float))
    n = len(arr)
    if n == 0:
        return lambda v: 0.0
    if n == 1:
        return lambda v: 0.5

    def f(v):
        lo = bisect.bisect_left(arr, v)
        hi = bisect.bisect_right(arr, v)
        return (0.5 * (lo + hi)) / n
    return f


def build_pc_norm(feats):
    """FEATS: {frame: {src: [[4 维], ...75]}} → 同结构，前三维换成该帧内百分位。"""
    out = {}
    for fk, per_src in feats.items():
        cols = {j: [] for j in NORM_PC_IDX}
        for _, blocks in per_src.items():
            for b in blocks:
                if b[0] <= 0:
                    continue
                for j in NORM_PC_IDX:
                    cols[j].append(b[j])
        fns = {j: _pct_map(cols[j]) for j in NORM_PC_IDX}
        norm_src = {}
        for sname, blocks in per_src.items():
            nb = []
            for b in blocks:
                if b[0] <= 0:
                    nb.append(list(b))
                    continue
                row = list(b)
                for j in NORM_PC_IDX:
                    row[j] = fns[j](b[j])
                nb.append(row)
            norm_src[sname] = nb
        out[fk] = norm_src
    return out


def build_energy_norm(rows):
    """rows 的 slots 能量 → {frame: 百分位函数}。"""
    per_frame = defaultdict(list)
    for r in rows:
        for sl in r["slots"]:
            per_frame[int(r["frame"])].append(float(sl[4]))
    return {f: _pct_map(v) for f, v in per_frame.items()}


def check_range(feats, idxs=NORM_PC_IDX):
    """K2 自检：归一化后这些列必须落在 [0,1]。"""
    bad = 0
    for _, per_src in feats.items():
        for _, blocks in per_src.items():
            for b in blocks:
                if b[0] <= 0:
                    continue
                for j in idxs:
                    if not (0.0 <= b[j] <= 1.0):
                        bad += 1
    return bad


def build_pc_aug(feats):
    """3.2.1：保留 4 个绝对量，另追加 3 个帧内分位 → 每块 7 维点云特征。

    顺序：[npts, zspan, zhigh, density, npts_pct, zspan_pct, zhigh_pct]
    """
    out = {}
    for fk, per_src in feats.items():
        cols = {j: [] for j in NORM_PC_IDX}
        for _, blocks in per_src.items():
            for b in blocks:
                if b[0] <= 0:
                    continue
                for j in NORM_PC_IDX:
                    cols[j].append(b[j])
        fns = {j: _pct_map(cols[j]) for j in NORM_PC_IDX}
        aug_src = {}
        for sname, blocks in per_src.items():
            nb = []
            for b in blocks:
                if b[0] <= 0:
                    nb.append(list(b) + [0.0, 0.0, 0.0])
                    continue
                nb.append(list(b) + [fns[j](b[j]) for j in NORM_PC_IDX])
            aug_src[sname] = nb
        out[fk] = aug_src
    return out


def check_range_aug(feats):
    """K2：追加的 3 个分位列（索引 4,5,6）必须落在 [0,1]。"""
    bad = 0
    for _, per_src in feats.items():
        for _, blocks in per_src.items():
            for b in blocks:
                if b[0] <= 0:
                    continue
                for j in (4, 5, 6):
                    if not (0.0 <= b[j] <= 1.0):
                        bad += 1
    return bad

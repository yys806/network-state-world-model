#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Top-1 命中率 = 0 的健全性检查：真值当预测必须 1.0，随机必须 ≈ 1/组内候选数。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_s8b_eval import load_s8, metrics  # noqa: E402

rows = load_s8("s8b_labels.json")
y = np.array([r["soft_f1"] for r in rows])
print("真值当预测:", metrics(rows, y))
print("常数 0 当预测:", metrics(rows, np.zeros_like(y)))
rng = np.random.default_rng(0)
print("随机当预测:", metrics(rows, rng.random(len(y))))
# 组内候选数（用于算随机命中率的理论值）
import collections
c = collections.Counter((r["frame"], str(r["layer"])) for r in rows)
print("组数:", len(c), "| 平均组内候选数:", round(float(np.mean(list(c.values()))), 1),
      "| 随机命中率理论值 ≈", round(float(np.mean([1.0 / v for v in c.values()])), 4))
# 一个具体组：看模型最可能选什么、真值最好是什么
sub = [r for r in rows if r["frame"] == rows[0]["frame"]]
print("示例帧候选数:", len(sub), "| 真值 top3:", np.round(sorted([r["soft_f1"] for r in sub], reverse=True)[:3], 4))
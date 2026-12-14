#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.3 / Y1.5.1：训练期输入稳健化（可部署）。

## 背景
`3.2.2` 实测：仅把测试输入裁到**训练集范围**，跨场景 MAE 从 0.1483 降到 0.0668（降 55%）。
说明「输入越界外推」是失败的主放大器。本模块把它固化成训练期就成立的做法。

## 三步变换（只对漂移敏感的 5 个特征）
| 列 | 特征       | log1p | 中位数/IQR 居中缩放 | 裁到训练 [p0.5, p99.5] |
|----|-----------|-------|--------------------|----------------------|
| 3  | 能量       | ✅    | ✅                 | ✅                   |
| 7  | 点数       | ✅    | ✅                 | ✅                   |
| 8  | 高度跨度   | ✅    | ✅                 | ✅                   |
| 9  | 高于地面占比 | ❌    | ✅                 | ✅                   |
| 10 | 密度       | ✅    | ✅                 | ✅                   |

其余列（源 one-hot 0–2、字节 4、空间行 5、空间列 6）保持不变。

## 可部署性
所有统计量（中位数、IQR、分位边界）**只在训练集上拟合**，推理时原样套用，
**不需要任何测试数据信息**。

## 纪律
拟合时必须只用 mask==1 的真实块；padding 的 0 不得参与统计。
"""
import numpy as np

# 需要 log1p 的列
LOG_COLS = (3, 7, 8, 10)
# 只做居中缩放、不取对数的列
SCALE_ONLY_COLS = (9,)
# 全部参与变换的列
ALL_COLS = LOG_COLS + SCALE_ONLY_COLS


class RobustFit:
    """在训练集上拟合稳健统计量，然后对任意集合做同样的变换。"""

    def __init__(self, lo_q=0.5, hi_q=99.5):
        self.lo_q = lo_q
        self.hi_q = hi_q
        self.med = {}
        self.iqr = {}
        self.lo = {}
        self.hi = {}
        self.fitted = False

    def fit(self, X, M):
        """X:(n, n_max, dim)  M:(n, n_max)  1=真实块。"""
        if X.ndim != 3 or M.shape != X.shape[:2]:
            raise ValueError(f"形状不符：X{X.shape} M{M.shape}")
        for c in ALL_COLS:
            vals = X[:, :, c][M > 0]
            if vals.size == 0:
                raise ValueError(f"列 {c} 没有任何真实块，无法拟合")
            v = np.log1p(vals) if c in LOG_COLS else vals.astype(np.float64)
            self.med[c] = float(np.median(v))
            q1, q3 = np.percentile(v, [25, 75])
            self.iqr[c] = float(q3 - q1) if q3 > q1 else 1.0
            self.lo[c] = float(np.percentile(v, self.lo_q))
            self.hi[c] = float(np.percentile(v, self.hi_q))
        self.fitted = True
        return self

    def transform(self, X, M=None):
        """返回新数组（不原地修改）。mask==0 的位置保持 0。"""
        if not self.fitted:
            raise RuntimeError("先 fit 再 transform")
        Y = X.astype(np.float32).copy()
        valid = (M > 0) if M is not None else np.ones(X.shape[:2], bool)
        for c in ALL_COLS:
            vals = Y[:, :, c].astype(np.float64)
            v = np.log1p(vals) if c in LOG_COLS else vals
            z = (v - self.med[c]) / self.iqr[c]
            z = np.clip(z, self.lo[c], self.hi[c])
            Y[:, :, c] = np.where(valid, z, 0.0).astype(np.float32)
        if not np.isfinite(Y).all():
            raise ValueError("变换后出现 inf/NaN")
        return Y

    def summary(self):
        return {
            "log_cols": list(LOG_COLS),
            "scale_only_cols": list(SCALE_ONLY_COLS),
            "median": {k: round(v, 6) for k, v in self.med.items()},
            "iqr": {k: round(v, 6) for k, v in self.iqr.items()},
            "clip_lo": {k: round(v, 6) for k, v in self.lo.items()},
            "clip_hi": {k: round(v, 6) for k, v in self.hi.items()},
        }

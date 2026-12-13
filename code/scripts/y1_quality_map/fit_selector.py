#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 qmap_select_learn.py --phase train 的产物拟合逐块打分器 w

y = 软F1(样本) − 软F1(G)；x = 所选块特征的均值（7 维）
岭回归，标准化后求解，输出 w（原始尺度）。
用法：python fit_selector.py sel_train.json sel_w.json
"""
import json
import sys

import numpy as np


def main(src, dst):
    D = json.load(open(src, encoding="utf-8"))
    recs = D["recs"]
    g = {}
    for r in recs:
        if r["kind"] == "G":
            g[r["frame"]] = r["soft"]
    X, y = [], []
    for r in recs:
        if r["kind"] != "S" or r["frame"] not in g:
            continue
        f = np.array(r["feats"], dtype=float)
        X.append(f.mean(axis=0))
        y.append(r["soft"] - g[r["frame"]])
    X, y = np.array(X), np.array(y)
    print(f"样本 {len(y)} 条，特征 {X.shape[1]} 维，Δ 均值 {y.mean():+.4f} 标准差 {y.std():.4f}")
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    lam = 1.0
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    ws = np.linalg.solve(A, Xs.T @ y)
    w = ws / sd
    b = float(y.mean() - (mu / sd) @ ws)
    # 训练集内的秩相关（快速自检）
    pred = X @ w
    from scipy.stats import spearmanr
    rho = spearmanr(pred, y).statistic
    print(f"训练集内 Spearman = {rho:+.3f}")
    print("w =", np.round(w, 6).tolist(), " b =", round(b, 6))
    json.dump(dict(w=w.tolist(), b=b, mu=mu.tolist(), sd=sd.tolist(), n=len(y)),
              open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写入", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "sel_w.json")

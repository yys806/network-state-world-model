# -*- coding: utf-8 -*-
"""残差检验：用能量拟合质量后，其余 7 维能否预测残差"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
fr = np.array([r["frame"] for r in rows]); y = np.array([r["y"] for r in rows])
tr = (fr >= 100) & (fr <= 299); te = (fr >= 300) & (fr <= 399)

E = ["e_keep", "k_frac"]
R7 = ["k_frac","byte_frac","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]

def fit(feats, mask):
    X = np.array([[r[k] for k in feats] for r in rows])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6, random_state=0)
    m.fit(X[mask], y[mask])
    return m, X

m_e, Xe = fit(E, tr)
pred_e = np.zeros(len(rows)); pred_e[te] = m_e.predict(Xe[te])
resid = y - pred_e                       # 残差（能量解释不掉的部分）

print(f"能量模型在验证集的 R² = {1-np.sum((y[te]-pred_e[te])**2)/np.sum((y[te]-y[te].mean())**2):.3f}")

# 用 7 维预测残差（只在验证集评估；训练用训练段残差）
m_r, Xr = fit(R7, tr)
pred_r_train = np.zeros(len(rows)); pred_r_train[tr] = m_r.predict(Xr[tr])
resid_train = y - np.where(tr, pred_r_train, np.nan)   # 训练段残差（相对 7 维模型）
m_res, _ = fit(R7, tr)   # 占位
# 正确做法：用训练段的真实残差（y - 能量预测）训练残差模型
res_tr = (y - pred_e)[tr]
m_res = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6, random_state=0)
m_res.fit(Xr[tr], res_tr)
pred_res = np.zeros(len(rows)); pred_res[te] = m_res.predict(Xr[te])
r2_res = 1 - np.sum((resid[te]-pred_res[te])**2)/np.sum((resid[te]-resid[te].mean())**2)
print(f"用其余 7 维预测「残差」的 R² = {r2_res:.3f}")

rh = []
for f in sorted(set(fr[te].tolist())):
    s = te & (fr == f)
    if s.sum() >= 5 and len(set(resid[s])) > 1:
        v = spearmanr(pred_res[s], resid[s]).statistic
        if not np.isnan(v): rh.append(v)
print(f"残差预测的帧内 ρ 中位 = {np.median(rh):.3f} (n={len(rh)})")
print(f"残差本身的标准差 = {resid[te].std():.4f}")

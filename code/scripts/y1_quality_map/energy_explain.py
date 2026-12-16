# -*- coding: utf-8 -*-
"""零成本检验：能量能解释多少质量差异（对比只用能量 vs 全部特征）"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
fr = np.array([r["frame"] for r in rows])
y = np.array([r["y"] for r in rows])

ALL = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
ONLY_E = ["e_keep","k_frac"]            # 只有能量相关
NO_E = ["k_frac","byte_frac","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]

tr = (fr >= 100) & (fr <= 299); te = (fr >= 300) & (fr <= 399)

def run(feats, name):
    X = np.array([[r[k] for k in feats] for r in rows])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6, random_state=0)
    m.fit(X[tr], y[tr])
    p = np.zeros(len(rows)); p[te] = m.predict(X[te])
    r2 = 1 - np.sum((y[te]-p[te])**2)/np.sum((y[te]-y[te].mean())**2)
    # 帧内排序
    rh = []
    for f in sorted(set(fr[te].tolist())):
        s = te & (fr == f)
        if s.sum() >= 5 and len(set(y[s])) > 1:
            v = spearmanr(p[s], y[s]).statistic
            if not np.isnan(v): rh.append(v)
    print(f"{name:22s} R²={r2:.3f}  帧内ρ中位={np.median(rh):.3f}")

run(ONLY_E, "只用能量(e_keep+k)")
run(NO_E, "不用能量(其余7维)")
run(ALL, "全部8维")

# 帧内：能量排序 vs 质量排序 的直接相关
rh_e = []
for f in sorted(set(fr[te].tolist())):
    s = te & (fr == f)
    if s.sum() >= 5 and len(set(y[s])) > 1:
        v = spearmanr(np.array([r["e_keep"] for r in rows])[s], y[s]).statistic
        if not np.isnan(v): rh_e.append(v)
print(f"\n帧内「能量保留率 vs 质量」ρ中位 = {np.median(rh_e):.3f}  (n={len(rh_e)})")

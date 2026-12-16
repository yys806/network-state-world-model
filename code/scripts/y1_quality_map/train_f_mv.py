# -*- coding: utf-8 -*-
"""1.0.9 在运动段（100-499）上重训 f 并跑三关"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json, numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
FEAT = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
fr = np.array([r["frame"] for r in rows])
X = np.array([[r[k] for k in FEAT] for r in rows]); y = np.array([r["y"] for r in rows])
print(f"样本 {len(rows)}，帧 {fr.min()}-{fr.max()}，帧数 {len(set(fr.tolist()))}")

tr = (fr>=100)&(fr<=299); va = (fr>=300)&(fr<=399); te = (fr>=400)&(fr<=499)
print(f"训练 {tr.sum()} 验证 {va.sum()} 测试 {te.sum()}")

m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=0)
m.fit(X[tr], y[tr])

def r2(a,b):
    return 1-np.sum((a-b)**2)/np.sum((a-a.mean())**2)

def frame_rho(mask, pred, minplans=5):
    rs=[]
    full = np.zeros(len(rows)); full[mask] = pred
    for f in sorted(set(fr[mask].tolist())):
        s = mask & (fr==f)
        if s.sum()>=minplans and len(set(y[s]))>1:
            v = spearmanr(full[s], y[s]).statistic
            if not np.isnan(v): rs.append(v)
    return np.array(rs)

for name, mask in [("训练",tr),("验证",va),("测试",te)]:
    p = m.predict(X[mask])
    rs = frame_rho(mask, p)
    print(f"{name}: R²={r2(y[mask],p):.3f}  逐帧ρ中位={np.median(rs):.3f} (n={len(rs)})")

# 策略点：同帧同预算下跨策略的排序
te_pred = np.zeros(len(rows)); te_pred[te] = m.predict(X[te])
pts=[]
for f in sorted(set(fr[te].tolist())):
    for kb in sorted(set(round(r["used_bytes"]/1024) for r in rows if r["frame"]==f)):
        s = te & (fr==f) & np.array([round(r["used_bytes"]/1024)==kb for r in rows])
        if s.sum()>=3 and len(set(y[s]))>1:
            v = spearmanr(te_pred[s], y[s]).statistic
            if not np.isnan(v): pts.append(v)
print(f"测试集策略点 ρ 中位 = {np.median(pts):.3f} (n={len(pts)})")

# -*- coding: utf-8 -*-
"""f 三关：同协议对比运动段与静止段
用法: train_f_cmp.py <json> <tr_lo> <tr_hi> <va_lo> <va_hi> <te_lo> <te_hi>
"""
import json, sys, numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

path = sys.argv[1]
b = [int(x) for x in sys.argv[2:8]]
rows = json.load(open(path))["rows"]
FEAT = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
fr = np.array([r["frame"] for r in rows])
X = np.array([[r[k] for k in FEAT] for r in rows]); y = np.array([r["y"] for r in rows])
kb = np.array([round(r["used_bytes"]/1024) for r in rows])
print(f"数据：{len(rows)} 样本，帧 {fr.min()}-{fr.max()}")

tr=(fr>=b[0])&(fr<=b[1]); va=(fr>=b[2])&(fr<=b[3]); te=(fr>=b[4])&(fr<=b[5])
print(f"训练 {tr.sum()} 验证 {va.sum()} 测试 {te.sum()}")
m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=0)
m.fit(X[tr], y[tr])
r2 = lambda a,p: 1-np.sum((a-p)**2)/np.sum((a-a.mean())**2)
pred = np.zeros(len(rows)); pred[tr]=m.predict(X[tr]); pred[va]=m.predict(X[va]); pred[te]=m.predict(X[te])

def frho(mask, minplans=5):
    rs=[]
    for f in sorted(set(fr[mask].tolist())):
        s = mask & (fr==f)
        if s.sum()>=minplans and len(set(y[s]))>1:
            v = spearmanr(pred[s], y[s]).statistic
            if not np.isnan(v): rs.append(v)
    return np.array(rs)

for name, mask in [("训练",tr),("验证",va),("测试",te)]:
    rs = frho(mask)
    print(f"{name}: R2={r2(y[mask],pred[mask]):.3f}  逐帧rho中位={np.median(rs):.3f} (n={len(rs)})")

pts=[]
for f in sorted(set(fr[te].tolist())):
    for k in sorted(set(kb[te & (fr==f)].tolist())):
        s = te & (fr==f) & (kb==k)
        if s.sum()>=4 and len(set(y[s]))>1:
            v = spearmanr(pred[s], y[s]).statistic
            if not np.isnan(v): pts.append(v)
print(f"测试集策略点 rho 中位 = {np.median(pts):.3f} (n={len(pts)})" if pts else "测试集策略点：样本不足（每组<4 方案）")

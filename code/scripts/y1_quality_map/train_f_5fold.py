# -*- coding: utf-8 -*-
"""f 三关：5 折连续时间块（与旧协议一致），用于运动段 vs 全段对比"""
import json, sys, numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

path = sys.argv[1]
rows = json.load(open(path))["rows"]
FEAT = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
frames = sorted({r["frame"] for r in rows}); fmap = {f:i for i,f in enumerate(frames)}
X = np.array([[r[k] for k in FEAT] for r in rows]); y = np.array([r["y"] for r in rows])
fi = np.array([fmap[r["frame"]] for r in rows]); kb = np.array([round(r["used_bytes"]/1024) for r in rows])
n = len(frames); edges = np.linspace(0, n, 6).astype(int)
pred = np.zeros(len(y))
for i in range(5):
    te = (fi>=edges[i])&(fi<edges[i+1]); gap = max(1,int(0.03*n))
    tr = (fi<edges[i]-gap)|(fi>=edges[i+1]+gap)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=0)
    m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
r2 = 1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
rh=[]
for f in frames:
    s = fi==fmap[f]
    if s.sum()>=5 and len(set(y[s]))>1:
        v = spearmanr(pred[s], y[s]).statistic
        if not np.isnan(v): rh.append(v)
pts=[]
for f in frames:
    for k in sorted(set(kb[fi==fmap[f]].tolist())):
        s = (fi==fmap[f])&(kb==k)
        if s.sum()>=4 and len(set(y[s]))>1:
            v = spearmanr(pred[s], y[s]).statistic
            if not np.isnan(v): pts.append(v)
print(f"{path.split(chr(92))[-1]}  帧 {frames[0]}-{frames[-1]} ({n} 帧, {len(rows)} 样本)")
print(f"  5折 OOF: R2={r2:.3f}  逐帧rho中位={np.median(rh):.3f} (n={len(rh)})  策略点rho中位={np.median(pts):.3f} (n={len(pts)})")

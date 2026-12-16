# -*- coding: utf-8 -*-
"""D3 后续·零成本摸底：用现有 U(S) 模型算子集对差分，与实测 ΔQ 比排序"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json, itertools
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
FEAT = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
fr = np.array([r["frame"] for r in rows])
X = np.array([[r[k] for k in FEAT] for r in rows]); y = np.array([r["y"] for r in rows])

tr = (fr >= 100) & (fr <= 299)
m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=0)
m.fit(X[tr], y[tr])

def eval_pairs(lo, hi, tag):
    pred = m.predict(X)
    rhos, signs, diffs = [], [], []
    for f in sorted(set(fr[(fr>=lo)&(fr<=hi)].tolist())):
        idx = np.where(fr == f)[0]
        if len(idx) < 3: continue
        for a, b in itertools.combinations(idx, 2):
            dq = y[a] - y[b]
            du = pred[a] - pred[b]
            if abs(dq) < 1e-9: continue
            diffs.append(abs(dq)); rhos.append(du); signs.append(np.sign(du) == np.sign(dq))
            rhos[-1] = du
    diffs = np.array(diffs); rhos = np.array(rhos); signs = np.array(signs)
    rho_all = spearmanr(rhos, diffs*signs).statistic if len(diffs) > 2 else float("nan")
    print(f"{tag}: 对数 {len(diffs)}  差分-实测 Spearman = {spearmanr(rhos, [d*s for d,s in zip(diffs,signs)]).statistic:.3f}  符号一致率 {signs.mean():.1%}")
    # 按 |ΔQ| 分层
    q = np.percentile(diffs, [50, 75, 90])
    for lo_, hi_, name in [(0, q[0], "小差(<=P50)"), (q[0], q[1], "中差(P50-P75)"), (q[1], q[2], "较大(P75-P90)"), (q[2], 9e9, "最大(>P90)")]:
        s = (diffs >= lo_) & (diffs < hi_)
        if s.sum() > 10:
            print(f"    {name}: n={s.sum():5d} 符号一致率 {signs[s].mean():.1%}  ρ={spearmanr(rhos[s], diffs[s]*signs[s]).statistic:.3f}")

eval_pairs(300, 399, "验证段 300-399")

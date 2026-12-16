# -*- coding: utf-8 -*-
"""1.1.4 拆 1.0.9 数据：为什么验证段 300-399 塌方"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json, numpy as np
rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
for r in rows:
    r["y"] = 2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"]+1e-9)
FEAT = ["k_frac","byte_frac","e_keep","e_cv","top20_frac","cover_frac","dist_mean","adj_frac"]
segs = {"训练 100-299":(100,299), "验证 300-399":(300,399), "测试 400-499":(400,499)}
print("段             样本  y中位  y标准差  tp中位  fn中位  帧数")
for name,(lo,hi) in segs.items():
    R=[r for r in rows if lo<=r["frame"]<=hi]
    y=np.array([r["y"] for r in R]); tp=np.array([r["tp"] for r in R]); fn=np.array([r["fn"] for r in R])
    print(f"{name:14s} {len(R):5d}  {np.median(y):.3f}  {y.std():.3f}  {np.median(tp):5.0f}  {np.median(fn):5.0f}  {len({r['frame'] for r in R}):4d}")
print("\n特征均值对比（训练 vs 验证 vs 测试）")
print("特征          训练    验证    测试   验证-训练")
for k in FEAT:
    a=np.mean([r[k] for r in rows if 100<=r["frame"]<=299])
    b=np.mean([r[k] for r in rows if 300<=r["frame"]<=399])
    c=np.mean([r[k] for r in rows if 400<=r["frame"]<=499])
    print(f"{k:12s} {a:7.3f} {b:7.3f} {c:7.3f}  {b-a:+7.3f}")
# 预算分布
import collections
print("\n每段预算分布(kB):", {n: dict(collections.Counter(round(r['used_bytes']/1024) for r in rows if lo<=r['frame']<=hi)) for n,(lo,hi) in segs.items()})

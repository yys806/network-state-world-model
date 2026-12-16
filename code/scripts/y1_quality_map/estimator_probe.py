#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零成本诊断：用已有的 4,857 条真实标签，检验"集合特征 + 帧级上下文"能否把跨帧相关拉起来。

不跑 GPU、不开机。目的：在花钱造随机子集标签之前，先判断瓶颈是"数据分布窄"还是"特征/结构不够"。
输出 results/s9v4/estimator_probe.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import Counter

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

P = str(_repo / "code/artifacts/experiments/legacy-replay")
LAB = f"{P}/results/s9v2/m200v3_5layer.json"
CTX = f"{P}/results/s9v3/frame_ctx.json"
OUT = f"{P}/results/s9v4/estimator_probe.json"

BUDGET = {"20k": 20_000, "40k": 40_000, "60k": 60_000, "120k": 120_000}


def feats(row, ctx):
    slots = row["slots"]
    types = Counter(s[0] for s in slots)
    energies = [float(s[4]) for s in slots]
    by_src = Counter((s[0], int(s[1])) for s in slots)
    k = len(slots)
    b = float(row["bytes"])
    bud = BUDGET.get(str(row["layer"]), 40_000)
    c = ctx.get(str(row["frame"])) or {}
    v = [k, types["E"], types["V"], types["R"], types["D"],
         b, b / bud, len(by_src),
         max(by_src.values()) / k if k else 0.0,
         float(np.mean(energies)) if energies else 0.0,
         float(np.percentile(energies, 95)) if energies else 0.0,
         float(np.max(energies)) if energies else 0.0,
         float(row["layer"] == "20k"), float(row["layer"] == "40k"),
         float(row["layer"] == "60k"), float(row["layer"] == "120k"),
         float(c.get("k_ref", 0) or 0), float(c.get("bytes_ref", 0) or 0),
         float(c.get("energy_p95", 0) or 0), float(c.get("n_src_cand", 0) or 0),
         float(c.get("speed_mean", 0) or 0), float(c.get("speed_max", 0) or 0),
         float(c.get("yaw_rate_abs", 0) or 0)]
    return v


def main() -> int:
    rows = json.load(open(LAB, encoding="utf-8"))["rows"]
    ctx = json.load(open(CTX, encoding="utf-8"))["rows"]
    rows = [r for r in rows if r.get("slots")]
    X = np.array([feats(r, ctx) for r in rows], float)
    y = np.array([float(r["soft_f1"]) for r in rows], float)
    fr = np.array([int(r["frame"]) for r in rows])

    # 🔴 只在帧级上下文真实存在的帧上做（frame_ctx 仅覆盖 140–239）；
    # 否则 40–139 的上下文全为 0，会变成"帧段指示器"泄漏。
    have_ctx = np.array([bool(ctx.get(str(f))) for f in fr])
    tr = (fr >= 140) & (fr < 200) & have_ctx
    te = (fr >= 200) & (fr <= 239) & have_ctx
    print(f"上下文可用帧：训练 {int(tr.sum())} 条 / 留出 {int(te.sum())} 条（仅 140–239）")
    print(f"训练 {tr.sum()} 条 / 留出 {te.sum()} 条 | 特征 {X.shape[1]} 维")

    m = GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=3,
                                  subsample=0.9, random_state=0)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])

    rho_all = float(spearmanr(pred, y[te]).statistic)
    mae = float(np.mean(np.abs(pred - y[te])))
    base = float(np.mean(np.abs(y[te] - y[tr].mean())))

    rhos = []
    for f in sorted(set(fr[te])):
        i = np.where(fr[te] == f)[0]
        if len(i) >= 3 and len(set(y[te][i])) > 1:
            rhos.append(float(spearmanr(pred[i], y[te][i]).statistic))
    rho_frame = float(np.median(rhos)) if rhos else float("nan")

    out = {
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "n_features": int(X.shape[1]),
        "spearman_cross_frame": round(rho_all, 4),
        "spearman_frame_median": round(rho_frame, 4),
        "mae": round(mae, 4),
        "baseline_mean_mae": round(base, 4),
        "beats_baseline": bool(mae < base),
        "note": "零成本诊断：只用帧级上下文真实存在的帧（140–239）；不含 gt/tp/fp 特征",
        "compare": {"prev_cross_rho": 0.3717, "prev_mae": 0.0529, "prev_baseline": 0.0459},
    }
    import os
    os.makedirs(f"{P}/results/s9v4", exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

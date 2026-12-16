#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.4.6 G1：代理质量模型（GBDT）训练与留出校验。

训练：results/s9v3/s5_s1.json（60 帧 × 10 条）
留出：results/s9v3/s5_s2.json（40 帧 × 5 条，帧 200–239，未参与训练）
判据（2.4.5 G1）：留出集 Spearman ≥ 0.50 且 MAE ≤ 0.10
输出：results/s9v3/s5_g1.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

P = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3")
FEATS = ["M", "p", "k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes",
         "src_frac_max", "n_src", "n_src_missing", "ego_present",
         "bytes_over_budget", "k_over_ref"]


def mat(rows):
    X = []
    for r in rows:
        v = [float(r.get(f, 0) or 0) for f in FEATS]
        v += [float(x) for x in (r.get("age_hist") or [0, 0, 0, 0])]
        X.append(v)
    y = np.array([float(r["soft_f1"]) for r in rows])
    return np.array(X), y


def main() -> int:
    s1 = json.load(open(f"{P}/s5_s1.json", encoding="utf-8"))
    s2 = json.load(open(f"{P}/s5_s2.json", encoding="utf-8"))
    Xtr, ytr = mat(s1["rows"])
    Xte, yte = mat(s2["rows"])
    print(f"训练 {Xtr.shape} 留出 {Xte.shape} | 特征 {len(FEATS)+4} 维")

    model = GradientBoostingRegressor(random_state=0, n_estimators=400,
                                      learning_rate=0.05, max_depth=3,
                                      subsample=0.9)
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    rho = float(spearmanr(pred, yte).statistic)
    mae = float(np.mean(np.abs(pred - yte)))
    # 按帧内排序（决策真正用到的量）
    frames = [r["frame"] for r in s2["rows"]]
    rhos = []
    for f in sorted(set(frames)):
        idx = [i for i, x in enumerate(frames) if x == f]
        if len(idx) >= 3 and len(set(yte[idx])) > 1:
            rhos.append(float(spearmanr(pred[idx], yte[idx]).statistic))
    rho_frame = float(np.median(rhos)) if rhos else float("nan")

    gate = bool(rho >= 0.50 and mae <= 0.10)
    out = {
        "n_train": len(ytr), "n_test": len(yte),
        "features": FEATS + ["age0", "age1", "age2", "age3"],
        "spearman_pooled": round(rho, 4),
        "spearman_frame_median": round(rho_frame, 4),
        "mae": round(mae, 4),
        "baseline_mean_mae": round(float(np.mean(np.abs(yte - ytr.mean()))), 4),
        "G1_threshold": {"spearman": 0.50, "mae": 0.10},
        "G1_pass": gate,
        "train_frames": s1["meta"].get("frames"),
        "test_frames": s2["meta"].get("frames"),
    }
    json.dump(out, open(f"{P}/s5_g1.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())

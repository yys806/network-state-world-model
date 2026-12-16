#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.4.7 B1：加帧级上下文重训代理，验 G1a / G1b。

特征 = 原 18 维（集合结构）+ 帧级可观测量（严禁真值派生量）
模型 = M-abs（绝对 soft F1）与 M-delta（相对同帧锚点差值）
输出 = results/s9v3/s5_g1b.json；退出码 0=双闸全过
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

P = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3")
BAN = ("gt", "tp", "fp", "soft_f1", "f1")
SET_FEATS = ["M", "p", "k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes",
             "src_frac_max", "n_src", "n_src_missing", "ego_present",
             "bytes_over_budget", "k_over_ref"]
FRAME_FEATS = ["k_ref", "bytes_ref", "energy_p95", "energy_med", "n_src_cand",
               "speed_mean", "speed_max", "n_agents", "yaw_rate_abs"]


def load(p):
    return json.load(open(f"{P}/{p}", encoding="utf-8"))


def build(rows, ctx):
    feats = SET_FEATS + FRAME_FEATS
    for f in feats:
        assert not any(b == f.lower() or f.lower().endswith(b) for b in BAN), f"泄漏特征: {f}"
    X, y, fr, isanc = [], [], [], []
    for r in rows:
        c = ctx.get(str(r["frame"])) or ctx.get(r["frame"]) or {}
        v = [float(r.get(f, 0) or 0) for f in SET_FEATS]
        v += [float(c.get(f, 0) or 0) for f in FRAME_FEATS]
        v += [float(x) for x in (r.get("age_hist") or [0, 0, 0, 0])]
        X.append(v)
        y.append(float(r["soft_f1"]))
        fr.append(int(r["frame"]))
        isanc.append(bool(r.get("is_anchor")))
    return np.array(X), np.array(y), np.array(fr), np.array(isanc), feats + [f"age{i}" for i in range(4)]


def fit(X, y):
    m = GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=3,
                                  subsample=0.9, random_state=0)
    m.fit(X, y)
    return m


def main() -> int:
    ctx = load("frame_ctx.json")["rows"]
    s1, s2 = load("s5_s1.json"), load("s5_s2.json")

    Xtr, ytr, _, _, F = build(s1["rows"], ctx)
    Xte, yte, frte, anc_te, _ = build(s2["rows"], ctx)
    print(f"训练 {Xtr.shape} 留出 {Xte.shape} | 特征 {len(F)} 维（帧级 {len(FRAME_FEATS)}）")

    # ---- M-abs ----
    m_abs = fit(Xtr, ytr)
    pred_abs = m_abs.predict(Xte)
    rho_abs = float(spearmanr(pred_abs, yte).statistic)
    mae_abs = float(np.mean(np.abs(pred_abs - yte)))
    mae_base = float(np.mean(np.abs(yte - ytr.mean())))
    g1a = bool(rho_abs >= 0.50 and mae_abs <= 0.08 and mae_abs < mae_base)

    # ---- M-delta：相对同帧锚点 ----
    anchor = {}
    for r in s1["rows"] + s2["rows"]:
        if r.get("is_anchor"):
            anchor[int(r["frame"])] = float(r["soft_f1"])
    keep_tr = [i for i, f in enumerate(s1["rows"]) if int(s1["rows"][i]["frame"]) in anchor]
    Xd, yd = [], []
    for i in keep_tr:
        f = int(s1["rows"][i]["frame"])
        Xd.append(Xtr[i])
        yd.append(ytr[i] - anchor[f])
    m_del = fit(np.array(Xd), np.array(yd))

    idx = [i for i in range(len(s2["rows"])) if int(s2["rows"][i]["frame"]) in anchor and not anc_te[i]]
    pd_ = m_del.predict(Xte[idx])
    yd_ = np.array([yte[i] - anchor[int(s2["rows"][i]["frame"])] for i in idx])
    fr_ = [int(s2["rows"][i]["frame"]) for i in idx]

    rhos = []
    for f in sorted(set(fr_)):
        sel = [j for j, x in enumerate(fr_) if x == f]
        if len(sel) >= 3 and len(set(yd_[sel])) > 1:
            rhos.append(float(spearmanr(pd_[sel], yd_[sel]).statistic))
    rho_frame = float(np.median(rhos)) if rhos else float("nan")
    dmae = float(np.mean(np.abs(pd_ - yd_)))
    g1b = bool(rho_frame >= 0.50 and dmae <= 0.04)

    out = {
        "n_train": len(ytr), "n_test": len(yte), "n_train_delta": len(yd),
        "n_test_delta": len(idx), "features": F, "frame_features": FRAME_FEATS,
        "M_abs": {"spearman": round(rho_abs, 4), "mae": round(mae_abs, 4),
                  "mean_baseline_mae": round(mae_base, 4), "G1a_pass": g1a},
        "M_delta": {"spearman_frame_median": round(rho_frame, 4), "delta_mae": round(dmae, 4),
                    "G1b_pass": g1b, "n_frames_used": len(set(fr_))},
        "thresholds": {"G1a": {"spearman": 0.5, "mae": 0.08}, "G1b": {"spearman": 0.5, "dmae": 0.04}},
        "both_pass": g1a and g1b,
    }
    json.dump(out, open(f"{P}/s5_g1b.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if (g1a and g1b) else 1


if __name__ == "__main__":
    sys.exit(main())

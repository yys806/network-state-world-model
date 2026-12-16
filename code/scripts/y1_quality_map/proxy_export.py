#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 M-delta 代理（GBDT）导出成纯数组 JSON，供云端 numpy 推理。

云端 scipy 已坏（numpy 版本不兼容），因此不允许云端依赖 sklearn/scipy。
导出内容：每棵树的 children_left/right、feature、threshold、value + 归一化常数。
输出：results/s9v3/proxy_mdelta.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

P = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3")
SET_FEATS = ["M", "p", "k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes",
             "src_frac_max", "n_src", "n_src_missing", "ego_present",
             "bytes_over_budget", "k_over_ref"]
FRAME_FEATS = ["k_ref", "bytes_ref", "energy_p95", "energy_med", "n_src_cand",
               "speed_mean", "speed_max", "n_agents", "yaw_rate_abs"]
FEATS = SET_FEATS + FRAME_FEATS + ["age0", "age1", "age2", "age3"]


def build(rows, ctx):
    X, y, fr, anc = [], [], [], []
    for r in rows:
        c = ctx.get(str(r["frame"])) or ctx.get(r["frame"]) or {}
        v = [float(r.get(f, 0) or 0) for f in SET_FEATS]
        v += [float(c.get(f, 0) or 0) for f in FRAME_FEATS]
        v += [float(x) for x in (r.get("age_hist") or [0, 0, 0, 0])]
        X.append(v); y.append(float(r["soft_f1"]))
        fr.append(int(r["frame"])); anc.append(bool(r.get("is_anchor")))
    return np.array(X), np.array(y), np.array(fr), np.array(anc)


def main() -> int:
    ctx = json.load(open(f"{P}/frame_ctx.json", encoding="utf-8"))["rows"]
    s1 = json.load(open(f"{P}/s5_s1.json", encoding="utf-8"))
    s2 = json.load(open(f"{P}/s5_s2.json", encoding="utf-8"))

    Xtr, ytr, _, _ = build(s1["rows"], ctx)
    anchor = {}
    for r in s1["rows"] + s2["rows"]:
        if r.get("is_anchor"):
            anchor[int(r["frame"])] = float(r["soft_f1"])

    idx = [i for i in range(len(s1["rows"])) if int(s1["rows"][i]["frame"]) in anchor]
    Xd = Xtr[idx]
    yd = np.array([ytr[i] - anchor[int(s1["rows"][i]["frame"])] for i in idx])

    m = GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=3,
                                  subsample=0.9, random_state=0)
    m.fit(Xd, yd)

    trees = []
    for est in m.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "left": t.children_left.tolist(),
            "right": t.children_right.tolist(),
            "feat": t.feature.tolist(),
            "thr": [float(x) for x in t.threshold],
            "val": [float(x) for x in t.value[:, 0, 0]],
        })
    payload = {
        "features": FEATS,
        "init": float(m.init_.constant_[0]) if hasattr(m.init_, "constant_") else 0.0,
        "learning_rate": float(m.learning_rate),
        "n_trees": len(trees),
        "trees": trees,
        "trained_on": "批次A（帧 140–199，S1 600 条）",
        "target": "soft_f1 − 同帧锚点 soft_f1",
        "frame_ctx_keys": FRAME_FEATS,
        "note": "纯数组推理；云端禁依赖 sklearn/scipy",
    }
    json.dump(payload, open(f"{P}/proxy_mdelta.json", "w", encoding="utf-8"))
    print(f"导出 {len(trees)} 棵树 → {P}/proxy_mdelta.json")
    print("特征数", len(FEATS), "| 训练样本", len(yd))
    return 0


if __name__ == "__main__":
    sys.exit(main())

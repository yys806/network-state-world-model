#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.2 估价器训练与**纯准确度**验收（本机 CPU，0 元）。

口径（C47 后）：U 只估"内容新鲜的一组块"的检测质量，**不与任何基线比高低**。
验收 = 准确度四条：帧内相关、MAE、跨帧相关、每 k 段 MAE。
另报一条"常数均值误差"**只作量表参考**，不是竞赛对手。

数据：旧 4,857 条（8 规则 × 4 层 × 200 帧）+ 新 1,422 条（富候选，12 帧）。
切分：按帧 5 折（GroupKFold），出折外预测后再算指标——避免"用训练集自评"。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_estimator as te  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OLD = P / "results/s9v2/m200v3_5layer.json"
NEW = P / "results/s9v4/s1b_labels.json"
OUT = P / "results/s9v4/u_estimator_gbdt.json"



CTX = json.load(open(str(P / "results/s9v3/frame_ctx.json"), encoding="utf-8"))["rows"]
LABELS = ("V", "R", "D")   # 车(V)/路侧(R)/无人机(D) —— 已核对两批标签的实际取值


def feat(row):
    """只用行内 + 帧级可观测量，不含任何真值或代理容量。C47 后年龄不进 U。"""
    slots = row["slots"]
    srcs = [str(s[0]) for s in slots]
    energy = np.array([float(s[4]) for s in slots], float)
    k = len(slots)
    n_src = len(set(srcs))
    cnt = [srcs.count(lab) for lab in LABELS]
    e_sort = np.sort(energy)[::-1]
    top3 = float(e_sort[:3].sum())
    ctx = CTX.get(str(row["frame"]), {})
    return [k, float(row["bytes"]), float(row["bytes"]) / float(row["budget"]),
            float(n_src), float(energy.sum()), float(energy.mean()),
            float(np.percentile(energy, 95)), float(energy.max()),
            top3, float(top3 / max(energy.sum(), 1e-9)),
            *[float(c) for c in cnt],
            float(ctx.get("ego_speed", 0.0)), float(ctx.get("turn_intensity", 0.0))]



def load():
    rows = []
    for src in (OLD, NEW):
        d = json.load(open(src, encoding="utf-8"))
        for r in d["rows"]:
            if not r.get("slots"):
                continue
            r["frame"] = int(r["frame"])
            r["soft_f1"] = float(r["soft_f1"])
            r["k"] = len(r["slots"])
            if "budget" not in r:      # 旧表只存层名，预算按层名还原（十进制，与账户一致）
                r["budget"] = {"20k": 20000, "40k": 40000,
                               "60k": 60000, "120k": 120000}[str(r["layer"])]
            if "ids" not in r:      # 旧表只有 slots，补出块 id
                r["ids"] = tuple(tuple(s[:4]) for s in r["slots"])
            if "ages" not in r:     # 旧表全是零龄（内容新鲜）
                r["ages"] = [0] * r["k"]
            r["_has_ctx"] = str(r["frame"]) in CTX
            rows.append(r)
    return rows


def main() -> int:
    rows = load()
    frames = sorted({r["frame"] for r in rows})
    print(f"样本 {len(rows)} 条，帧 {len(frames)}（{frames[0]}–{frames[-1]}）")

    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    rows = [r for r in rows if r.get("_has_ctx")]
    if len(rows) < 500:
        raise RuntimeError(f"可用样本过少：{len(rows)}")
    X = np.array([feat(r) for r in rows], float)
    y = np.array([r["soft_f1"] for r in rows], float)
    g = np.array([r["frame"] for r in rows])
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("特征或标签含非有限值")

    oof = np.full(len(y), np.nan)
    base = np.full(len(y), np.nan)   # 折内常数均值，仅作量表参考
    for tr, te_idx in GroupKFold(n_splits=5).split(X, y, groups=g):
        m = GradientBoostingRegressor(n_estimators=250, learning_rate=.05, max_depth=3,
                                      subsample=.9, random_state=0)
        m.fit(X[tr], y[tr])
        oof[te_idx] = m.predict(X[te_idx])
        base[te_idx] = float(y[tr].mean())
    if not np.isfinite(oof).all():
        raise RuntimeError("折外预测不完整")

    mt = te.metrics(rows, oof)
    mae = float(np.abs(oof - y).mean())
    mae_base = float(np.abs(base - y).mean())
    gain = 1.0 - mae / mae_base

    # 折内配对 bootstrap：MAE 是否显著优于常数均值（准确度意义上的"有用"）
    rng = np.random.default_rng(0)
    diff = np.abs(base - y) - np.abs(oof - y)   # >0 表示模型更准
    byf = {}
    for i, f in enumerate(g):
        byf.setdefault(int(f), []).append(i)
    fr = sorted(byf)
    bs = []
    for _ in range(3000):
        pick = rng.integers(0, len(fr), len(fr))
        idx = [i for p in pick for i in byf[fr[p]]]
        bs.append(float(diff[idx].mean()))
    lo, hi = np.percentile(bs, [2.5, 97.5])

    res = {
        "n_rows": len(rows), "n_frames": len(frames),
        "split": "按帧 GroupKFold(5)，折外预测后统一算指标",
        "accuracy": {
            "GA_frame_spearman_median": mt["G_A_frame_spearman_median"],
            "GB_mae": round(mae, 4),
            "GC_cross_frame_spearman": mt["G_C_cross_frame_spearman"],
            "GD_mae_by_k": {k: round(v, 4) for k, v in mt["G_D_mae_by_k"].items()},
        },
        "scale_reference": {
            "const_mean_mae": round(mae_base, 4),
            "mae_reduction_vs_const": round(gain, 4),
            "paired_bootstrap_ci95": [round(lo, 4), round(hi, 4)],
            "note": "常数均值只作误差量级参考，不是竞赛对手；U 的验收只认准确度",
        },
        "undefined_frames": mt["undefined_spearman_frames"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

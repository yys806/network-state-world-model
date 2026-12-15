#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y2.1 内容时效独立层：拟合"旧了打几折"的函数（C47 后：年龄不进 U）。

思路（避免除法爆炸）：
    真实质量 ≈ Ũ(S) · f(s)，  f(s) = α + β·s + γ·s²
其中 Ũ(S) 是**冻结的集合网**在"同一组块、不看年龄"下的预测（即"如果它是新鲜的能拿多少"）；
s = 组内陈旧比例（陈旧 = 年龄 ≥ 1 帧）。

于是把 y 对 [Ũ, Ũ·s, Ũ·s²] 做最小二乘即可，无需逐条除 Ũ。

数据：`results/s9v3/s9_age_merged.json`（6,857 条，年龄 0–3，含 stale_ratio 与 soft_f1）。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .checkpoint_io import load_weights
    from .run_paths import RESULTS, checked_output
    from .y1_setnet import BUDGET, SRC_IDX, SetNet, blocks
else:
    from checkpoint_io import load_weights
    from run_paths import RESULTS, checked_output
    from y1_setnet import BUDGET, SRC_IDX, SetNet, blocks


def blocks_as_recorded_in_275(row):
    """Reproduce the original feature mix-up using source order as a spatial row."""
    features = []
    for source, source_row, _, col, energy, size in row["slots"]:
        source_type = [0.0, 0.0, 0.0]
        source_type[SRC_IDX[str(source)]] = 1.0
        features.append(source_type + [float(energy), float(size), float(source_row), float(col)])
    return np.array(features, float)


def evaluate(data, checkpoint, *, historical_features=False):
    d = json.loads(data.read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("valid") and r.get("slots")]

    ck = load_weights(checkpoint)
    net = SetNet(); net.load_state_dict(ck["state"]); net.eval()
    data_max = max(len(r["slots"]) for r in rows)
    n_max = data_max if historical_features else int(ck.get("n_max", data_max))
    encode_blocks = blocks_as_recorded_in_275 if historical_features else blocks
    X = np.zeros((len(rows), n_max, 7), np.float32)
    M = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    for i, r in enumerate(rows):
        b = encode_blocks(r)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        # 原 2.7.5 用实际字节构造特征。2.7.6 修正为与训练一致的预算编码。
        if historical_features:
            byte_count = r["bytes"]
            budget_feature = byte_count / (120000.0 if byte_count > 40000 else 40000.0)
        else:
            budget_feature = BUDGET[str(r["layer"])] / 120000.0
        E[i] = [budget_feature, len(b) / n_max]
    Xn = (X - ck["mu"]) / ck["sd"]; En = (E - ck["emu"]) / ck["esd"]
    with torch.no_grad():
        U = net(torch.from_numpy(Xn), torch.from_numpy(M), torch.from_numpy(En)).numpy()

    y = np.array([float(r["soft_f1"]) for r in rows])
    s = np.array([float(r["stale_ratio"]) for r in rows])

    # 设计矩阵：y ≈ Ũ·(α + β s + γ s²)
    A = np.stack([U, U * s, U * s * s], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    alpha, beta, gamma = (float(c) for c in coef)

    def f(x):
        return alpha + beta * x + gamma * x * x

    table = {f"{p}%": round(f(p / 100), 4) for p in (0, 25, 50, 75, 100)}

    # 对照：加性模型 y ≈ Ũ + (a + b·s + c·s²)，避免乘性模型的基线偏移干扰
    Aa = np.stack([np.ones_like(s), s, s * s], axis=1)
    ca, *_ = np.linalg.lstsq(Aa, y - U, rcond=None)
    pa = U + Aa @ ca
    r2a = 1 - float(((y - pa) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    a_, b_, c_ = (float(t) for t in ca)
    additive = {"offset": round(a_, 4), "slope": round(b_, 4), "curv": round(c_, 4),
                "r2": round(r2a, 4),
                "drop_by_stale": {f"{p}%": round(a_ + b_ * p / 100 + c_ * (p / 100) ** 2, 4)
                                  for p in (0, 25, 50, 75, 100)}}
    # 分组实测对照（按陈旧比例分箱）
    bins = [(0.0, 0.001), (0.001, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999), (0.999, 1.01)]
    binned = []
    for lo, hi in bins:
        m = (s >= lo) & (s < hi)
        if m.sum() < 20:
            continue
        binned.append({"stale_bin": f"[{lo},{hi})", "n": int(m.sum()),
                       "truth_mean": round(float(y[m].mean()), 4),
                       "U_fresh_mean": round(float(U[m].mean()), 4),
                       "ratio_truth_over_U": round(float(y[m].mean() / max(U[m].mean(), 1e-6)), 4)})

    # 单调性检查：f 在 [0,1] 上是否单调递减
    grid = np.linspace(0, 1, 101)
    fv = f(grid)
    monotone = bool(np.all(np.diff(fv) <= 1e-9))

    # 决定性检验：只用 Ũ 的模型 vs 加年龄项的模型，R² 差多少
    A0 = U.reshape(-1, 1)
    c0, *_ = np.linalg.lstsq(A0, y, rcond=None)
    p0 = A0 @ c0
    r2_u_only = 1 - float(((y - p0) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    incremental = {"r2_U_only": round(r2_u_only, 4), "r2_with_age": round(r2, 4),
                   "delta_r2": round(r2 - r2_u_only, 4),
                   "verdict": ("年龄项有增量" if r2 - r2_u_only > 0.02
                               else "年龄项几乎无增量（不该进模型）")}

    res = {"incremental_test": incremental, "n_rows": len(rows),
           "model": "y ≈ U_fresh · (alpha + beta·s + gamma·s²)，s = 陈旧比例",
           "alpha": round(alpha, 4), "beta": round(beta, 4), "gamma": round(gamma, 4),
           "r2": round(r2, 4),
           "discount_table": table,
           "monotone_decreasing": monotone,
           "drop_0_to_100_pct": round(f(1.0) - f(0.0), 4),
           "binned_check": binned,
           "U_frozen_note": "Ũ 来自场景 A 训练的集合网；本数据同场景，故不涉跨场景偏移",
           "additive_model": additive, "caveat": "陈旧比例与组内块数有关（陈旧块可能被 trim），binned 表里的比值是粗对照"}
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RESULTS / "s9v3/s9_age_merged.json")
    parser.add_argument("--checkpoint", type=Path, default=RESULTS / "s9v4/u_final.pt")
    parser.add_argument("--out", type=Path, help="Optional JSON path outside the input and archived results")
    parser.add_argument("--historical-features", action="store_true",
                        help="仅复核 2.7.5 留档数值，使用后来纠正的旧特征编码")
    args = parser.parse_args()
    output = checked_output(args.out) if args.out else None
    if output in (args.data.resolve(), args.checkpoint.resolve()):
        parser.error("--out must differ from the input and checkpoint")
    torch.set_num_threads(1)
    result = evaluate(args.data, args.checkpoint, historical_features=args.historical_features)
    res = json.dumps(result, ensure_ascii=False, indent=2)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(res, encoding="utf-8")
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

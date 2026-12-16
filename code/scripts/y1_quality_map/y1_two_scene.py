#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.7 双场景训练：场景 A 全量 + S8 的 8 帧训练，留出 4 帧测（0 元）。

对照基线（2.7.4）：只用 A 训练、零样本到 S8 → 帧内 0.7154、MAE 0.1456。
本脚本要回答：多一个场景能带来多少改善（判据见 2.7.8 预注册）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import load  # noqa: E402
from y1_pool_audit import MLP, build, pool_stats  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_twoscene.json"
BUD = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
SEEDS = (0, 1, 2)


def load_s8():
    rows = []
    for r in json.load(open(P / "results/s9v4/s8_labels.json", encoding="utf-8"))["rows"]:
        r["frame"] = int(r["frame"]); r["soft_f1"] = float(r["soft_f1"])
        r["budget"] = BUD[str(r["layer"])]
        rows.append(r)
    return rows


def main() -> int:
    torch.set_num_threads(2)
    a_rows = load()
    b_rows = load_s8()
    fr_b = sorted({r["frame"] for r in b_rows})
    n = len(fr_b)
    if n < 8:
        raise RuntimeError(f"S8 帧数太少（{n}），不足以划分")
    # 等距取 4 帧做测试，其余训练
    test_frames = {fr_b[int(round((k + 0.5) * n / 4))] for k in range(4)}
    train_b = {f for f in fr_b if f not in test_frames}

    # 候选池：两场景各自按帧算（并集口径，不跨场景混；帧号会相撞）
    pool_a = pool_stats(a_rows)
    pool_b = pool_stats(b_rows)
    Xa, Ya = build(a_rows, pool_a)
    Xb, Yb = build(b_rows, pool_b)

    tr_b = np.array([r["frame"] in train_b for r in b_rows])
    te_b = np.array([r["frame"] in test_frames for r in b_rows])
    Xtr = np.concatenate([Xa, Xb[tr_b]]); Ytr = np.concatenate([Ya, Yb[tr_b]])
    Xte, Yte = Xb[te_b], Yb[te_b]

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtrn, Xten = (Xtr - mu) / sd, (Xte - mu) / sd
    from scipy.stats import spearmanr
    fr_te = np.array([r["frame"] for r in b_rows])[te_b]

    per_seed = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = MLP(Xtr.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
        lossf = nn.MSELoss()
        xt, yt = torch.from_numpy(Xtrn), torch.from_numpy(Ytr)
        for _ in range(400):
            m.train()
            perm = torch.randperm(len(Ytr))
            for i in range(0, len(Ytr), 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                lossf(m(xt[idx]), yt[idx]).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            pred = m(torch.from_numpy(Xten)).numpy()
        within = [float(spearmanr(pred[fr_te == f], Yte[fr_te == f]).statistic)
                  for f in test_frames if np.ptp(pred[fr_te == f]) > 0 and np.ptp(Yte[fr_te == f]) > 0]
        mae = float(np.abs(pred - Yte).mean())
        base = float(np.abs(Yte.mean() - Yte).mean())
        rec = {"seed": seed, "frame_spearman": round(float(np.median(within)), 4),
               "mae": round(mae, 4), "const_mean_mae": round(base, 4),
               "n_test": int(te_b.sum())}
        per_seed.append(rec)
        print(rec, flush=True)

    mae_prev = 0.1456
    agg_mae = float(np.mean([r["mae"] for r in per_seed]))
    agg_sp = float(np.mean([r["frame_spearman"] for r in per_seed]))
    res = {
        "n_train_A": len(a_rows), "n_train_B_frames": len(train_b), "n_test_frames": len(test_frames),
        "train_frames_B": sorted(train_b), "test_frames_B": sorted(test_frames),
        "per_seed": per_seed,
        "summary": {"frame_spearman_mean": round(agg_sp, 4), "mae_mean": round(agg_mae, 4),
                    "mae_improvement_vs_A_only": round(1 - agg_mae / mae_prev, 4)},
        "criteria": {"D1_frame_spearman>=0.60": agg_sp >= 0.60,
                     "D2_mae<=0.08": agg_mae <= 0.08,
                     "D3_improve>=30%": (1 - agg_mae / mae_prev) >= 0.30},
        "baseline_A_only": {"frame_spearman": 0.7154, "mae": mae_prev},
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("summary", "criteria")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

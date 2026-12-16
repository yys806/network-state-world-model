#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3 跨场景外推评估：用场景 A 训好的 U，**一次不重训**，直接预测 S8 标签。

判据（预注册 2.7.2）：
    K3  有效标签率 ≥30%
    X-A 帧内相关中位 ≥0.60
    X-B MAE ≤0.08 且显著优于 S8 自己的常数均值（配对 bootstrap 下界 >0）
    X-C 跨帧相关 ≥0.50
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, blocks  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
CKPT = P / "results/s9v4/u_final.pt"
LAB = P / "results/s9v4/s8_labels.json"
CTX = json.load(open(str(P / "results/s9v3/frame_ctx.json"), encoding="utf-8"))["rows"]
OUT = P / "results/s9v4/cross_scene.json"


def main() -> int:
    torch.set_num_threads(2)
    d = json.load(open(LAB, encoding="utf-8"))
    rows = []
    for r in d["rows"]:
        r["frame"] = int(r["frame"])
        r["soft_f1"] = float(r["soft_f1"])
        if "budget" not in r:
            r["budget"] = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}[str(r["layer"])]
        rows.append(r)
    if not rows:
        raise RuntimeError("S8 标签为空")
    nz = float(np.mean([r["soft_f1"] > 0 for r in rows]))

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)  # 本机自己写的文件
    net = SetNet()
    net.load_state_dict(ck["state"])
    net.eval()
    H, mu, sd = ck["hidden"], ck["mu"], ck["sd"]
    emu, esd = ck["emu"], ck["esd"]

    n_max = int(ck.get("n_max", max(len(blocks(r)) for r in rows)))  # 用训练时的分母
    X = np.zeros((len(rows), n_max, 7), np.float32)
    M = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n_max]
    Xn = (X - mu) / sd
    En = (E - emu) / esd
    with torch.no_grad():
        pred = net(torch.from_numpy(Xn), torch.from_numpy(M), torch.from_numpy(En)).numpy()

    y = np.array([r["soft_f1"] for r in rows], float)
    fr = np.array([r["frame"] for r in rows])
    from scipy.stats import spearmanr
    within = []
    for f in np.unique(fr):
        m = fr == f
        if np.ptp(pred[m]) == 0 or np.ptp(y[m]) == 0:
            continue
        within.append(float(spearmanr(pred[m], y[m]).statistic))
    cross = float(spearmanr(pred, y).statistic) if len(within) > 1 else float("nan")
    mae = float(np.abs(pred - y).mean())
    base = float(np.abs(y.mean() - y).mean())

    rng = np.random.default_rng(0)
    diff = np.abs(y.mean() - y) - np.abs(pred - y)
    byf = {}
    for i, f in enumerate(fr):
        byf.setdefault(int(f), []).append(i)
    frames = sorted(byf)
    bs = []
    for _ in range(3000):
        pick = rng.integers(0, len(frames), len(frames))
        idx = [i for p in pick for i in byf[frames[p]]]
        bs.append(float(diff[idx].mean()))
    lo, hi = np.percentile(bs, [2.5, 97.5])

    res = {
        "n_rows": len(rows), "n_frames": len(frames),
        "truth_mean": round(float(y.mean()), 4),
        "pred_mean": round(float(pred.mean()), 4),
        "K3_nonzero_rate": round(nz, 4),
        "X_A_frame_spearman_median": round(float(np.median(within)), 4),
        "X_B_mae": round(mae, 4),
        "X_B_const_mean_mae": round(base, 4),
        "X_B_paired_ci95": [round(lo, 4), round(hi, 4)],
        "X_C_cross_frame_spearman": round(cross, 4),
        "passed": {
            "K3": nz >= 0.30,
            "X_A": float(np.median(within)) >= 0.60,
            "X_B": mae <= 0.08 and lo > 0,
            "X_C": cross >= 0.50,
        },
        "note": "S8 帧级上下文（速度/转弯）在场景 A 的表里没有 → 这两维按 0 输入；"
                "这是本测试的已知限制，不是模型选择",
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

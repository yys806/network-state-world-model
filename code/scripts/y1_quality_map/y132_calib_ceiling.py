#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：11 维模型跨场景失败，是「只有水平错」还是「排序也错」？

用已训好的 u_final11.pt 直接预测场景 B，然后做三件事：
  ① 原样 MAE
  ② 减掉「整场景均值偏移」后的 MAE（oracle 水平校准上界）
  ③ 减掉「每帧均值偏移」后的 MAE（oracle 帧级校准上界）
  ④ 帧内 Spearman（排序能力，不受水平偏移影响）

用途：判断「加一层水平校准层」能不能救 X-B。
  若 ② 的 MAE 已 ≤0.08 且明显优于常数均值 0.0420 → 校准层有希望
  若 ② 仍不优于常数 → 问题不在水平，在排序

只读，不改任何东西，0 元。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
CKPT = P / "results/s9v4/u_final11.pt"
LAB = P / "results/s9v4/s8_labels.json"
FEAT_B = P / "results/s9v4/y132_block_features_s8.json"
SRC_IDX = {"V": 0, "R": 1, "D": 2}
SRC_TAG = {0: "V", 1: "R", 2: "D"}
BUDGET = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
DIM = 11


class SetNet(torch.nn.Module):
    def __init__(self, dim=DIM, H=64):
        super().__init__()
        self.phi = torch.nn.Sequential(torch.nn.Linear(dim, H), torch.nn.ReLU(),
                                       torch.nn.Linear(H, H), torch.nn.ReLU())
        self.head = torch.nn.Sequential(torch.nn.Linear(3 * H + 2, H), torch.nn.ReLU(),
                                        torch.nn.Linear(H, 32), torch.nn.ReLU(),
                                        torch.nn.Linear(32, 1))

    def forward(self, x, mask, extra):
        h = self.phi(x) * mask.unsqueeze(-1)
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        pooled = torch.cat([h.sum(1), h.sum(1) / cnt,
                            h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values], dim=1)
        return self.head(torch.cat([pooled, extra], dim=1)).squeeze(-1)


def main():
    feats = json.load(open(str(FEAT_B), encoding="utf-8"))
    rows = json.load(open(str(LAB), encoding="utf-8"))["rows"]
    for r in rows:
        r["frame"] = int(r["frame"])
        r["soft_f1"] = float(r["soft_f1"])
        if "budget" not in r:
            r["budget"] = BUDGET[str(r["layer"])]

    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    net = SetNet(ck.get("dim", DIM), ck["hidden"])
    net.load_state_dict(ck["state"])
    net.eval()
    mu, sd = ck["mu"], ck["sd"]
    emu, esd = ck["emu"], ck["esd"]
    n_max = int(ck["n_max"])

    X = np.zeros((len(rows), n_max, DIM), np.float32)
    M = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    for i, r in enumerate(rows):
        fk = str(r["frame"])
        bl = []
        for s in r["slots"]:
            si = SRC_IDX[str(s[0])]
            oh = [0.0, 0.0, 0.0]
            oh[si] = 1.0
            bid = int(s[2]) * 15 + int(s[3])
            bl.append(oh + [float(s[4]), float(s[5]), float(s[2]), float(s[3])]
                      + [float(x) for x in feats[fk][SRC_TAG[si]][bid]])
        b = np.array(bl, float)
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

    mae0 = float(np.abs(pred - y).mean())
    base = float(np.abs(y.mean() - y).mean())

    # ② 整场景均值偏移（用真值均值做 oracle，仅诊断上界）
    p1 = pred - (pred.mean() - y.mean())
    mae1 = float(np.abs(p1 - y).mean())

    # ③ 每帧均值偏移（oracle）
    p2 = pred.copy()
    for f in np.unique(fr):
        m = fr == f
        p2[m] = pred[m] - (pred[m].mean() - y[m].mean())
    mae2 = float(np.abs(p2 - y).mean())

    # ④ 帧内排序（不受水平影响）
    within = []
    for f in np.unique(fr):
        m = fr == f
        if np.ptp(pred[m]) == 0 or np.ptp(y[m]) == 0:
            continue
        within.append(float(spearmanr(pred[m], y[m]).statistic))
    xa = float(np.median(within))

    res = {
        "n": len(rows), "frames": int(len(np.unique(fr))),
        "truth_mean": round(float(y.mean()), 4),
        "pred_mean": round(float(pred.mean()), 4),
        "const_mean_mae": round(base, 4),
        "MAE_原样": round(mae0, 4),
        "MAE_减整场景偏移_oracle": round(mae1, 4),
        "MAE_减每帧偏移_oracle": round(mae2, 4),
        "X_A_帧内排序": round(xa, 4),
        "结论": {
            "水平校准能否救X-B": "能" if mae1 <= 0.08 and mae1 < base else "不能",
            "帧内排序是否达标": "是" if xa >= 0.60 else "否",
        },
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

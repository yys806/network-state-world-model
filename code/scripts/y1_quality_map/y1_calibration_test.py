#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场景级校准测试：零样本跨场景高估，用目标场景少量帧定平移能否救回 MAE。

诚实边界：校准**用到了目标场景标签**（S8 的 6 帧），所以这不是零样本结果；
两折交替（6 帧校准 / 6 帧评估），只报**评估折**的数字。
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
BUD = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}


def main() -> int:
    rows = []
    for r in json.load(open(P / "results/s9v4/s8_labels.json", encoding="utf-8"))["rows"]:
        r["frame"] = int(r["frame"]); r["soft_f1"] = float(r["soft_f1"])
        r["budget"] = BUD[str(r["layer"])]
        rows.append(r)
    ck = torch.load(P / "results/s9v4/u_final.pt", map_location="cpu", weights_only=False)
    net = SetNet(); net.load_state_dict(ck["state"]); net.eval()
    n = int(ck.get("n_max", max(len(blocks(r)) for r in rows)))  # 用训练时的分母
    X = np.zeros((len(rows), n, 7), np.float32); M = np.zeros((len(rows), n), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r); X[i, :len(b)] = b; M[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n]
    Xn = (X - ck["mu"]) / ck["sd"]; En = (E - ck["emu"]) / ck["esd"]
    with torch.no_grad():
        pred = net(torch.from_numpy(Xn), torch.from_numpy(M), torch.from_numpy(En)).numpy()
    y = np.array([r["soft_f1"] for r in rows]); fr = np.array([r["frame"] for r in rows])
    frames = sorted(set(fr.tolist()))

    def mae(p, mask):
        return float(np.abs(p - y)[mask].mean())

    zero = mae(pred, np.ones_like(y, bool))
    folds = []
    for offset in (0, 1):
        cal, ev = frames[offset::2], frames[1 - offset::2]
        mc = np.isin(fr, cal); me = np.isin(fr, ev)
        shift = float(np.median(y[mc] - pred[mc]))
        scale = float(np.std(y[mc]) / max(np.std(pred[mc]), 1e-6))
        aff = scale * (pred - pred[mc].mean()) + y[mc].mean()
        folds.append({"n_eval_frames": len(ev), "shift": round(shift, 4),
                      "scale": round(scale, 3),
                      "mae_shift": round(mae(pred + shift, me), 4),
                      "mae_affine": round(mae(aff, me), 4)})
    out = {"zero_shot_mae": round(zero, 4),
           "truth_mean": round(float(y.mean()), 4),
           "pred_mean": round(float(pred.mean()), 4),
           "folds": folds,
           "note": "校准用到目标场景标签（6 帧），不是零样本；只报评估折"}
    json.dump(out, open(P / "results/s9v4/calibration_test.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

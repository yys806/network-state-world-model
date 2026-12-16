#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.4 水平校准层：只用场景 A 的折外预测拟合，零样本套到场景 B。

为什么这样做：如果偏移是"模型自身的系统性偏差"，用源域折外预测拟合的校准
就能把它去掉；如果偏移来自分布漂移，校准就修不好——这次就是要分清这两者。

做法：
 1. 5 折（按帧）出折外预测；
 2. **嵌套校准**：每折的校准器只用其余 4 折的折外预测拟合，评估本折 → 无泄漏；
 3. 用全部折外预测拟合最终校准器（等渗回归 / 线性），保存；
 4. 套到场景 B（零样本，不用目标标签），报 MAE 与偏差变化。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, blocks, load, pad  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/calibration_layer.json"
BUD = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}


def build(rows):
    X, M, E, Y = pad(rows)
    return X, M, E, Y


def predict(ck, rows):
    X, M, E, _ = build(rows)
    net = SetNet(); net.load_state_dict(ck["state"]); net.eval()
    with torch.no_grad():
        return net(torch.from_numpy((X - ck["mu"]) / ck["sd"]),
                   torch.from_numpy(M),
                   torch.from_numpy((E - ck["emu"]) / ck["esd"])).numpy()


def main() -> int:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(2)

    rows = load()
    X, M, E, Y = build(rows)
    g = np.array([r["frame"] for r in rows])
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    # 用与 --final 一致的全量标准化（避免每折重复训练；OOF 仍按折训练）
    Xn = (X - mu) / sd
    emu, esd = E.mean(0), E.std(0) + 1e-6
    En = (E - emu) / esd

    oof = np.full(len(Y), np.nan)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xn, Y, groups=g), 1):
        torch.manual_seed(k)
        net = SetNet()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        lossf = torch.nn.MSELoss()
        xt, mt, et, yt = map(torch.from_numpy, (Xn[tr], M[tr], En[tr], Y[tr]))
        for _ in range(220):
            net.train()
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            oof[te] = net(torch.from_numpy(Xn[te]), torch.from_numpy(M[te]),
                          torch.from_numpy(En[te])).numpy()
    if not np.isfinite(oof).all():
        raise RuntimeError("折外预测不完整")

    def stat(p):
        return {"mae": round(float(np.abs(p - Y).mean()), 4),
                "bias": round(float((p - Y).mean()), 4)}

    raw = stat(oof)

    # 嵌套校准：每折的校准器只用其余折的折外预测
    cal_oof = np.full(len(Y), np.nan)
    folds = list(GroupKFold(n_splits=5).split(Xn, Y, groups=g))
    for tr, te in folds:
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof[tr], Y[tr])
        cal_oof[te] = iso.predict(oof[te])
    isotonic_stat = stat(cal_oof)

    # 线性版（更保守，2 参数）
    lin_oof = np.full(len(Y), np.nan)
    for tr, te in folds:
        A = np.stack([np.ones(len(tr)), oof[tr]], 1)
        c, *_ = np.linalg.lstsq(A, Y[tr], rcond=None)
        lin_oof[te] = np.stack([np.ones(len(te)), oof[te]], 1) @ c
    lin_stat = stat(lin_oof)

    # 最终校准器（全折外拟合）用于跨场景零样本
    iso_all = IsotonicRegression(out_of_bounds="clip").fit(oof, Y)
    c_all, *_ = np.linalg.lstsq(np.stack([np.ones(len(oof)), oof], 1), Y, rcond=None)

    # 跨场景零样本
    ck = torch.load(P / "results/s9v4/u_final.pt", map_location="cpu", weights_only=False)
    s8 = []
    for r in json.load(open(P / "results/s9v4/s8_labels.json", encoding="utf-8"))["rows"]:
        r["frame"] = int(r["frame"]); r["soft_f1"] = float(r["soft_f1"])
        r["budget"] = BUD[str(r["layer"])]
        s8.append(r)
    p8 = predict(ck, s8)
    y8 = np.array([r["soft_f1"] for r in s8])

    def cross(p):
        return {"mae": round(float(np.abs(p - y8).mean()), 4),
                "bias": round(float((p - y8).mean()), 4),
                "pred_mean": round(float(p.mean()), 4)}

    cross_raw = cross(p8)
    cross_iso = cross(iso_all.predict(np.clip(p8, oof.min(), oof.max())))
    cross_lin = cross(np.stack([np.ones(len(p8)), p8], 1) @ c_all)

    out = {
        "in_scene_cv": {"raw": raw, "isotonic_nested": isotonic_stat, "linear_nested": lin_stat},
        "cross_scene_zero_shot": {"raw": cross_raw, "isotonic_from_A": cross_iso,
                                  "linear_from_A": cross_lin},
        "truth_mean_sceneB": round(float(y8.mean()), 4),
        "final_calibrator": {"kind": "isotonic", "x_thresholds": [round(float(v), 4) for v in iso_all.X_thresholds_],
                             "y_values": [round(float(v), 4) for v in iso_all.y_thresholds_]},
        "note": "跨场景的校准**没有使用任何场景 B 标签**（纯零样本）；"
                "若零样本校准修不掉偏移，说明是分布漂移而非模型偏差",
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "final_calibrator"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

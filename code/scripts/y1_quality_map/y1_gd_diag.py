#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.9.3-Y1.14 G-D 根因诊断：大集合段（k>=10）误差偏高是模型不行还是判据不合理。

四条互斥假设（预注册 2.9.3 定死）：
  H1 真值方差太小  -> 段内 std(真值) < 段内 MAE
  H2 帧级公共偏差  -> 去掉每帧均值后 MAE 显著下降
  H3 系统性收缩    -> std(pred)/std(true) < 0.7
  H4 池化表达力不足 -> 逐块加和基线在大集合段优于 SetNet

复用 y1_audit_setnet.oof_setnet（同 SetNet、同 blocked_folds、同 3 种子），不另写训练。
只做统计，不改任何既有结果文件。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_audit_setnet import oof_setnet          # noqa: E402
from y1_setnet import load, pad, SetNet         # noqa: E402
from y1_stratified_audit import blocked_folds   # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/y1_gd_diag.json"
BANDS = [(0, 4, "k<=4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 999, "k>=20")]


def band_of(k):
    for lo, hi, name in BANDS:
        if lo <= k <= hi:
            return name
    return "?"


def main() -> int:
    import torch
    torch.set_num_threads(2)
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    ks = np.array([len(r["slots"]) for r in rows])
    bands = np.array([band_of(int(k)) for k in ks])
    folds = blocked_folds(sorted(set(fr.tolist())))

    print(f"样本 {len(rows)} / {len(np.unique(fr))} 帧", flush=True)
    preds, Y = oof_setnet(rows, folds)          # 3 个种子的折外预测
    ok = np.isfinite(preds[0])
    preds = [p[ok] for p in preds]
    Y, fr, ks, bands = Y[ok], fr[ok], ks[ok], bands[ok]
    Pm = np.mean(np.stack(preds, 0), 0)          # 3 种子平均
    print(f"有效 {len(Y)} 条", flush=True)

    res = {"n": int(len(Y)), "bands": {}}

    # ---------- 基础：各段 MAE / 相关 / 真值 std ----------
    for name in [b[2] for b in BANDS]:
        m = bands == name
        if m.sum() < 20:
            continue
        mae = float(np.abs(Pm[m] - Y[m]).mean())
        within = []
        for f in np.unique(fr[m]):
            mm = m & (fr == f)
            if mm.sum() >= 5 and np.ptp(Pm[mm]) > 0 and np.ptp(Y[mm]) > 0:
                r = spearmanr(Pm[mm], Y[mm]).statistic
                if np.isfinite(r):
                    within.append(float(r))
        # 组内真值 std（帧 × 段）
        grp_std = []
        for f in np.unique(fr[m]):
            mm = m & (fr == f)
            if mm.sum() >= 3:
                grp_std.append(float(Y[mm].std()))
        res["bands"][name] = {
            "n": int(m.sum()),
            "mae": round(mae, 4),
            "within_spearman": round(float(np.mean(within)), 4) if within else None,
            "y_std_global": round(float(Y[m].std()), 4),
            "y_std_within_mean": round(float(np.mean(grp_std)), 4) if grp_std else None,
            "pred_std": round(float(Pm[m].std()), 4),
            "shrink_ratio": round(float(Pm[m].std() / max(Y[m].std(), 1e-9)), 4),
        }
        print(f"[{name}] n={m.sum()} MAE={mae:.4f} 帧内ρ={res['bands'][name]['within_spearman']} "
              f"真值std(全局)={Y[m].std():.4f} 真值std(帧内)={res['bands'][name]['y_std_within_mean']} "
              f"收缩比={res['bands'][name]['shrink_ratio']}", flush=True)

    # ---------- H1：真值方差太小 ----------
    h1 = {}
    for name in ("10-19", "k>=20"):
        b = res["bands"].get(name)
        if not b:
            continue
        h1[name] = {"y_std_within": b["y_std_within_mean"], "mae": b["mae"],
                    "signal_ratio": round(b["y_std_within_mean"] / max(b["mae"], 1e-9), 3)}
    res["H1_y_var_too_small"] = {
        "detail": h1,
        "verdict": all(v["y_std_within"] < 0.03 for v in h1.values()) if h1 else None,
        "note": "组内真值 std < 0.03 视为无信号；signal_ratio<1 表示噪声大于信号",
    }
    print(f"\nH1 真值方差: {json.dumps(res['H1_y_var_too_small'], ensure_ascii=False)}", flush=True)

    # ---------- H2：帧级公共偏差（去帧均值 = ΔU 代理）----------
    resid = Pm.copy()
    for f in np.unique(fr):
        m = fr == f
        resid[m] = Pm[m] - (Pm[m] - Y[m]).mean()   # 减去该帧平均残差
    h2 = {}
    for name in ("10-19", "k>=20"):
        m = bands == name
        if m.sum() < 20:
            continue
        mae_raw = float(np.abs(Pm[m] - Y[m]).mean())
        mae_res = float(np.abs(resid[m] - Y[m]).mean())
        h2[name] = {"mae_raw": round(mae_raw, 4), "mae_debiased": round(mae_res, 4),
                    "improve_pct": round(100 * (mae_raw - mae_res) / max(mae_raw, 1e-9), 1)}
    res["H2_frame_bias"] = {
        "detail": h2,
        "verdict": all(v["improve_pct"] >= 30 for v in h2.values()) if h2 else None,
        "note": "去帧均值后 MAE 改善 >=30% 视为帧级公共偏差显著（支持改 ΔU）",
    }
    print(f"H2 帧级偏差: {json.dumps(res['H2_frame_bias'], ensure_ascii=False)}", flush=True)

    # ---------- H3：系统性收缩 ----------
    h3 = {}
    for name in ("10-19", "k>=20"):
        m = bands == name
        if m.sum() < 20:
            continue
        slope = float(np.cov(Pm[m], Y[m])[0, 1] / max(np.var(Y[m]), 1e-9))
        h3[name] = {"shrink_ratio": res["bands"][name]["shrink_ratio"],
                    "slope": round(slope, 3)}
    res["H3_shrinkage"] = {
        "detail": h3,
        "verdict": all(v["shrink_ratio"] < 0.7 for v in h3.values()) if h3 else None,
        "note": "std(pred)/std(true)<0.7 或回归斜率<0.7 视为明显收缩",
    }
    print(f"H3 收缩: {json.dumps(res['H3_shrinkage'], ensure_ascii=False)}", flush=True)

    # ---------- H4：池化表达力（逐块加和基线）----------
    # 轻量基线：每块 7 维 -> 线性打分 -> 求和（对集合大小做归一），同一 blocked 切分
    X, M, E, Yp = pad(rows)
    X, M, E, Yp = X[ok], M[ok], E[ok], Yp[ok]
    per_seed_sum = []
    for seed in (0, 1, 2):
        oof = np.full(len(Yp), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu = X[tr].reshape(-1, 7).mean(0); sd = X[tr].reshape(-1, 7).std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
            # 闭式最小二乘：用 sum 池化 + 块数，拟合 y
            feats_tr = np.concatenate([Xtr.sum(1), M[tr].sum(1, keepdims=True), E[tr]], 1)
            feats_te = np.concatenate([Xte.sum(1), M[te].sum(1, keepdims=True), E[te]], 1)
            A = np.c_[feats_tr, np.ones(len(feats_tr))]
            w, *_ = np.linalg.lstsq(A, Yp[tr], rcond=None)
            oof[te] = np.c_[feats_te, np.ones(len(feats_te))] @ w
        per_seed_sum.append(oof)
    Sm = np.mean(np.stack(per_seed_sum, 0), 0)
    h4 = {}
    for name in ("10-19", "k>=20"):
        m = bands == name
        if m.sum() < 20:
            continue
        mae_setnet = float(np.abs(Pm[m] - Y[m]).mean())
        mae_sum = float(np.abs(Sm[m] - Y[m]).mean())
        h4[name] = {"mae_setnet": round(mae_setnet, 4), "mae_sum_baseline": round(mae_sum, 4),
                    "sum_better_by": round(mae_setnet - mae_sum, 4)}
    res["H4_pooling"] = {
        "detail": h4,
        "verdict": all(v["sum_better_by"] >= 0.01 for v in h4.values()) if h4 else None,
        "note": "逐块加和基线比 SetNet 好 >=0.01 视为池化丢信息",
    }
    print(f"H4 池化: {json.dumps(res['H4_pooling'], ensure_ascii=False)}", flush=True)

    # ---------- 裁决 ----------
    flags = {
        "H1": res["H1_y_var_too_small"]["verdict"],
        "H2": res["H2_frame_bias"]["verdict"],
        "H3": res["H3_shrinkage"]["verdict"],
        "H4": res["H4_pooling"]["verdict"],
    }
    hit = [k for k, v in flags.items() if v]
    res["verdict"] = {
        "flags": flags,
        "hits": hit,
        "conclusion": ("判据不合理：大集合段无信号，该段不应进 MAE 门槛" if flags.get("H1")
                       else ("需改目标为 ΔU" if flags.get("H2")
                             else ("需修收缩（排序损失/输出变换）" if flags.get("H3")
                                   else ("需改结构（池化丢信息）" if flags.get("H4")
                                         else "四条都不成立，根因不明，需更细诊断")))),
    }
    print(f"\n裁决: {json.dumps(res['verdict'], ensure_ascii=False)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

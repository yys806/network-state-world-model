#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-C 根因：误差分解（Claude 2026-12-13 建议第 1 步，零训练思路）。

要回答的唯一问题：
  Y1.3.4 两段超标的 0.0836 / 0.0858，到底是
    (甲) 帧间偏差（整帧估高或估低）—— 减掉每帧残差均值后应该掉到 0.08 以下
    (乙) 帧内分辨不足 —— 减掉后仍超标

⚠️ 这是**方向性诊断**，不是可部署结果：
   每帧残差均值是用该帧真值算出来的（上帝视角），实际选块时拿不到。
   它的用途只是判断「该往哪个方向补」，不能当作模型性能上报。

同时做 Claude 建议的第 3 步：看 B 组 k≤4 的残差符号与和 5 个量的相关。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import y132_features as M

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/y132_error_decomp.json"


def get_preds(block_dim, frame_dim, workers):
    """跑一组，返回 (preds[3], Y, fr, ks, E_full)。"""
    X, Mx, E, Y, fr, ks = M.build_arrays(block_dim, frame_dim)
    folds = M.blocked_folds(sorted(set(fr.tolist())))
    jobs, meta = [], []
    for seed in M.SEEDS:
        for k, (tr_f, te_f) in enumerate(folds):
            tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
            te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                continue
            jobs.append((seed, k, X[tr_idx], Mx[tr_idx], E[tr_idx], Y[tr_idx],
                         X[te_idx], Mx[te_idx], E[te_idx]))
            meta.append((seed, k, te_idx))
    with Pool(workers) as pool:
        out = pool.map(M.train_one, jobs, chunksize=1)
    per_seed = {s: np.full(len(Y), np.nan, np.float32) for s in M.SEEDS}
    for (seed, k, pred), (_, _, te_idx) in zip(out, meta):
        per_seed[seed][te_idx] = pred
    return [per_seed[s] for s in M.SEEDS], Y, fr, ks, E


def band_mae(pred, Y, ks):
    out = {}
    for lo, hi, nm in [(0, 4, "k<=4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 999, "k>=20")]:
        m = (ks >= lo) & (ks <= hi)
        if m.sum() < 20:
            continue
        out[nm] = round(float(np.abs(pred[m] - Y[m]).mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    res = {}
    t0 = time.time()

    # ---- A 组（基线）----
    print("=" * 70)
    print("A 组：块 7 + 帧 2（基线）")
    print("=" * 70)
    pa, Y, fr, ks, E_full = get_preds(7, 2, a.workers)
    ok = np.isfinite(pa[0])
    pa = [p[ok] for p in pa]; Yb = Y[ok]; frb = fr[ok]; ksb = ks[ok]
    Pa = np.mean(np.stack(pa, 0), 0)

    raw = band_mae(Pa, Yb, ksb)
    print(f"  原始各段：{raw}")

    # ---- 误差分解：减去每帧残差均值 ----
    resid = Pa - Yb
    frame_mean = {f: float(resid[frb == f].mean()) for f in np.unique(frb)}
    corr = np.array([frame_mean[f] for f in frb])
    Pc = Pa - corr
    fixed = band_mae(Pc, Yb, ksb)
    print(f"  减去每帧残差均值后：{fixed}")

    dec = {}
    for nm in raw:
        d = fixed[nm] - raw[nm]
        dec[nm] = {"raw": raw[nm], "after_frame_correction": fixed[nm],
                   "delta": round(d, 4),
                   "pass_after": bool(fixed[nm] <= 0.08),
                   "pass_before": bool(raw[nm] <= 0.08)}
        print(f"   {nm:>7}: {raw[nm]:.4f} → {fixed[nm]:.4f}  (Δ {d:+.4f})  "
              f"{'✅ 过' if fixed[nm] <= 0.08 else '❌ 仍不过'}")

    # 判断方向
    key = ["10-19", "k>=20"]
    both_pass = all(dec[k]["pass_after"] for k in key if k in dec)
    verdict = "帧间偏差为主" if both_pass else "帧内分辨不足为主（或两者都有）"
    print(f"\n🔴 方向判断：{verdict}")

    res["A"] = {"raw_bands": raw, "frame_corrected_bands": fixed,
                "decomposition": dec, "verdict": verdict,
                "frame_resid_mean_range": [round(min(frame_mean.values()), 4),
                                           round(max(frame_mean.values()), 4)]}

    # ---- B 组：看 k≤4 崩在哪 ----
    print()
    print("=" * 70)
    print("B 组：块 7 + 帧 7（诊断 k≤4 为什么崩）")
    print("=" * 70)
    pb, Y2, fr2, ks2, _ = get_preds(7, 7, a.workers)
    ok2 = np.isfinite(pb[0])
    pb = [p[ok2] for p in pb]; Yc = Y2[ok2]; frc = fr2[ok2]; ksc = ks2[ok2]
    Pb = np.mean(np.stack(pb, 0), 0)
    rawB = band_mae(Pb, Yc, ksc)
    print(f"  B 各段：{rawB}")

    m4 = ksc <= 4
    resb = Pb[m4] - Yc[m4]
    print(f"  k≤4 段：n={m4.sum()}  残差均值 {resb.mean():+.4f}  "
          f"（正=估高，负=估低）")
    print(f"           残差标准差 {resb.std():.4f}  绝对误差均值 {np.abs(resb).mean():.4f}")

    # 残差与 5 个候选量的相关（用该样本所属帧的值）
    E7 = M.build_arrays(7, 7)[2]
    Ec = E7[ok2][m4]
    cors = {}
    from scipy.stats import spearmanr
    for i, name in enumerate(M.CAND_KEYS):
        v = Ec[:, 2 + i]
        if np.ptp(v) == 0:
            cors[name] = None
            continue
        r = spearmanr(v, resb).statistic
        cors[name] = round(float(r), 4) if np.isfinite(r) else None
        print(f"    残差 vs {name:<12} ρ = {cors[name]}")

    # 误差是否集中在少数帧
    per_frame = {int(f): float(np.abs(Pb[m4 & (frc == f)] - Yc[m4 & (frc == f)]).mean())
                 for f in np.unique(frc[m4])}
    worst = sorted(per_frame.items(), key=lambda x: -x[1])[:5]
    print(f"  k≤4 误差最大的 5 帧：{[(f, round(v,4)) for f, v in worst]}")

    res["B"] = {"raw_bands": rawB,
                "k4_resid_mean": round(float(resb.mean()), 4),
                "k4_resid_std": round(float(resb.std()), 4),
                "k4_corr_with_features": cors,
                "k4_worst_frames": [[int(f), round(v, 4)] for f, v in worst]}

    res["_meta"] = {"wall_seconds": round(time.time() - t0, 1),
                    "note": ("误差分解用该帧真值算残差均值，是方向性诊断、不是可部署结果。"
                             "若减帧间后两段都过 0.08 → 问题在帧间；否则帧内。")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n总用时 {res['_meta']['wall_seconds']} 秒 → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

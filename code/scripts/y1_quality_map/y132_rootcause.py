#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-C 根因诊断：单独加一个候选量，看谁把 k≤4 打崩。

背景（3.0.6 结果）：帧级加 5 个候选量后，k≤4 段 MAE 从 0.0092 崩到 0.0592（6.4 倍）。
本脚本逐个单加，定位来源。

只跑 A 组基线 + 5 个单加，共 6 组 × 约 215 秒 ≈ 22 分钟。
跑法严格按 code/快速训练跑法.md（15 进程并行、每进程 1 线程、batch=64）。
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
OUT = P / "results/s9v4/y132_rootcause.json"


def run_single(name, extra_idx, workers):
    """extra_idx=None 表示基线（帧级 2 维）；否则只加第 extra_idx 个候选量。"""
    print(f"\n{'='*70}\n{name}\n{'='*70}")
    t0 = time.time()

    # 总是构造完整的 7 维帧级，再按需截取（避免 build_arrays 的维度分支）
    X, Mx, E_full, Y, fr, ks = M.build_arrays(7, 7)
    if extra_idx is None:
        E = E_full[:, :2].copy()
    else:
        E = np.concatenate([E_full[:, :2],
                            E_full[:, 2 + extra_idx:3 + extra_idx]], axis=1).copy()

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
    preds = [per_seed[s] for s in M.SEEDS]

    r = M.metrics(preds, Y, fr, ks)
    r["wall_seconds"] = round(time.time() - t0, 1)
    r["added"] = "base" if extra_idx is None else M.CAND_KEYS[extra_idx]
    print(f"  → MAE {r['mae']}  帧内 {r['within_spearman']}  "
          f"k≤4 {r['bands']['k<=4']['mae']:.4f}  10-19 {r['bands']['10-19']['mae']:.4f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    res = {}
    t_all = time.time()

    res["base"] = run_single("基线（帧级 2 维）", None, a.workers)
    for i, key in enumerate(M.CAND_KEYS):
        res[key] = run_single(f"只加 {key}", i, a.workers)

    print(f"\n{'='*70}\n汇总（k≤4 基线 {res['base']['bands']['k<=4']['mae']:.4f}）\n{'='*70}")
    print(f"{'加的什么':<20}{'MAE':>8}{'帧内':>8}{'k≤4':>9}{'10-19':>9}{'k≥20':>9}")
    print(f"{'基线':<20}{res['base']['mae']:>8.4f}{res['base']['within_spearman']:>8.4f}"
          f"{res['base']['bands']['k<=4']['mae']:>9.4f}"
          f"{res['base']['bands']['10-19']['mae']:>9.4f}"
          f"{res['base']['bands']['k>=20']['mae']:>9.4f}")
    worst = []
    for key in M.CAND_KEYS:
        r = res[key]
        d = r["bands"]["k<=4"]["mae"] - res["base"]["bands"]["k<=4"]["mae"]
        worst.append((d, key))
        print(f"{key:<20}{r['mae']:>8.4f}{r['within_spearman']:>8.4f}"
              f"{r['bands']['k<=4']['mae']:>9.4f}"
              f"{r['bands']['10-19']['mae']:>9.4f}"
              f"{r['bands']['k>=20']['mae']:>9.4f}"
              f"  (k≤4 Δ {d:+.4f})")

    worst.sort(reverse=True)
    print(f"\n🔴 k≤4 恶化最严重的：{worst[0][1]}（Δ {worst[0][0]:+.4f}）")

    res["_summary"] = {"k4_base": res["base"]["bands"]["k<=4"]["mae"],
                       "k4_delta_by_feature": {k: round(v, 4) for v, k in worst},
                       "worst": worst[0][1],
                       "total_seconds": round(time.time() - t_all, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n总用时 {res['_summary']['total_seconds']} 秒 → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

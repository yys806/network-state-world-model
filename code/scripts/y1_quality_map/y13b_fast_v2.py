#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.1-B 快速公平参照（v2：每个 job 自带切片，避免 Pool 传大数组的坑）。

提速来源只有一个：**15 个 (seed,fold) 任务并行**，每进程单线程。
训练语义与原实现逐字一致（batch=64、randperm、220 epoch、同一标准化、同一种子）。

🔴 已知限制（必须如实写在结果里）：
  torch 的线程数会改变浮点归约顺序。实测 fold0：
    threads=1/2/4 → MAE 0.0743
    threads=8     → MAE 0.0813
  多进程并行只能用 1 线程，因此本脚本的结果对应 threads=1。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
SEEDS = (0, 1, 2)
EPOCHS = 220
BATCH = 64
LR = 3e-3
WD = 1e-4


def build_arrays():
    from y1_setnet import load
    rows = load()
    fr = np.array([r["frame"] for r in rows], dtype=np.int32)
    ks = np.array([len(r["slots"]) for r in rows], dtype=np.int32)
    kmax = int(ks.max())
    SRC = {"V": 0, "R": 1, "D": 2}
    X = np.zeros((len(rows), kmax, 7), np.float32)
    M = np.zeros((len(rows), kmax), np.float32)
    Y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        for j, s in enumerate(r["slots"]):
            X[i, j, SRC.get(str(s[0]), 0)] = 1.0
            X[i, j, 3] = float(s[4])
            X[i, j, 4] = float(s[5])
            X[i, j, 5] = float(s[2])
            X[i, j, 6] = float(s[3])
            M[i, j] = 1.0
        Y[i] = float(r["soft_f1"])
    E = np.zeros((len(rows), 2), np.float32)
    for i, r in enumerate(rows):
        E[i, 0] = float(r.get("budget", 0)) / 120000.0
        E[i, 1] = len(r["slots"]) / float(kmax)
    return X, M, E, Y, fr, ks


def blocked_folds(frames):
    fs = sorted(frames)
    size = int(np.ceil(len(fs) / 5))
    out = []
    for b in range(5):
        blk = set(fs[b * size:(b + 1) * size])
        if not blk:
            continue
        lo, hi = min(blk), max(blk)
        out.append((set(f for f in fs if f < lo - 5 or f > hi + 5), blk))
    return out


def train_one(job):
    """job = (seed, k, Xtr, Mtr, Etr, Ytr, Xte, Mte, Ete) —— 自带切片。"""
    seed, k, Xtr, Mtr, Etr, Ytr, Xte, Mte, Ete = job
    import torch
    torch.set_num_threads(1)
    from y1_setnet import SetNet

    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    emu = Etr.mean(0)
    esd = Etr.std(0) + 1e-6

    torch.manual_seed(seed * 100 + k)
    net = SetNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.MSELoss()

    Xt = torch.from_numpy(np.ascontiguousarray((Xtr - mu) / sd))
    Mt = torch.from_numpy(np.ascontiguousarray(Mtr))
    Et = torch.from_numpy(np.ascontiguousarray((Etr - emu) / esd))
    Yt = torch.from_numpy(np.ascontiguousarray(Ytr))
    n = len(Ytr)

    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(net(Xt[j], Mt[j], Et[j]), Yt[j]).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(np.ascontiguousarray((Xte - mu) / sd)),
                   torch.from_numpy(np.ascontiguousarray(Mte)),
                   torch.from_numpy(np.ascontiguousarray((Ete - emu) / esd))).numpy()
    return seed, k, pred.astype(np.float32)


def run_parallel(X, M, E, Y, fr, workers):
    folds = blocked_folds(sorted(set(fr.tolist())))
    jobs, meta = [], []
    for seed in SEEDS:
        for k, (tr_f, te_f) in enumerate(folds):
            tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
            te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                continue
            jobs.append((seed, k,
                         X[tr_idx], M[tr_idx], E[tr_idx], Y[tr_idx],
                         X[te_idx], M[te_idx], E[te_idx]))
            meta.append((seed, k, te_idx))

    print(f"并行 {len(jobs)} 个 (seed,fold) 任务，{workers} 进程，每进程 1 线程")
    t0 = time.time()
    with Pool(workers) as pool:
        out = pool.map(train_one, jobs, chunksize=1)
    print(f"训练完成，用时 {time.time()-t0:.1f} 秒")

    per_seed = {s: np.full(len(Y), np.nan, np.float32) for s in SEEDS}
    for (seed, k, pred), (_, _, te_idx) in zip(out, meta):
        per_seed[seed][te_idx] = pred
    return [per_seed[s] for s in SEEDS], Y


def metrics(preds, Y, fr, ks):
    """指标口径逐字照抄 y1_audit_setnet.main() 的 glob()。"""
    from scipy.stats import spearmanr
    ok = np.isfinite(preds[0])
    preds = [p[ok] for p in preds]
    Y = Y[ok]; fr = fr[ok]; ks = ks[ok]

    maes, within, cross = [], [], []
    for p in preds:
        maes.append(float(np.abs(p - Y).mean()))
        within.append(float(np.median([
            spearmanr(p[fr == f], Y[fr == f]).statistic
            for f in np.unique(fr)
            if np.ptp(p[fr == f]) > 0 and np.ptp(Y[fr == f]) > 0
        ])))
        cross.append(float(spearmanr(p, Y).statistic))

    Pm = np.mean(np.stack(preds, 0), 0)
    bands = {}
    for lo, hi, name in [(0, 4, "k<=4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 999, "k>=20")]:
        m = (ks >= lo) & (ks <= hi)
        if m.sum() < 20:
            continue
        bw = [spearmanr(Pm[m & (fr == f)], Y[m & (fr == f)]).statistic
              for f in np.unique(fr[m])
              if np.ptp(Pm[m & (fr == f)]) > 0 and np.ptp(Y[m & (fr == f)]) > 0]
        bands[name] = {"n": int(m.sum()),
                       "mae": round(float(np.abs(Pm[m] - Y[m]).mean()), 4),
                       "within_spearman": round(float(np.median(bw)), 4) if bw else None,
                       "pass_008": bool(np.abs(Pm[m] - Y[m]).mean() <= 0.08)}

    return {
        "n": int(len(Y)), "frames": int(len(np.unique(fr))),
        "frame_range": [int(fr.min()), int(fr.max())],
        "mae": round(float(np.mean(maes)), 4),
        "mae_std": round(float(np.std(maes)), 4),
        "mae_per_seed": [round(x, 4) for x in maes],
        "within_spearman": round(float(np.mean(within)), 4),
        "cross_frame_spearman": round(float(np.mean(cross)), 4),
        "bands": bands,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--out", default=str(P / "results/s9v4/ref_audit_fast.json"))
    a = ap.parse_args()

    t0 = time.time()
    X, M, E, Y, fr, ks = build_arrays()
    print(f"{len(Y)} 条 / {len(set(fr.tolist()))} 帧，k 最大 {ks.max()}，"
          f"构建 {time.time()-t0:.1f}s")

    preds, Y2 = run_parallel(X, M, E, Y, fr, a.workers)
    res = metrics(preds, Y2, fr, ks)
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["config"] = {"seeds": list(SEEDS), "epochs": EPOCHS, "batch": BATCH,
                     "lr": LR, "wd": WD, "workers": a.workers,
                     "torch_threads_per_proc": 1,
                     "note": "线程数会改浮点归约顺序；本结果对应 threads=1"}

    print(f"\n全局：MAE {res['mae']}（std {res['mae_std']}，三种子 {res['mae_per_seed']}）")
    print(f"      帧内 ρ {res['within_spearman']}   跨帧 ρ {res['cross_frame_spearman']}")
    for name, v in res["bands"].items():
        print(f"  {name:>7} n={v['n']:>5} MAE={v['mae']:.4f} "
              f"ρ={v['within_spearman']} {'✅' if v['pass_008'] else '❌'}")
    print(f"\n总用时 {res['wall_seconds']} 秒")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

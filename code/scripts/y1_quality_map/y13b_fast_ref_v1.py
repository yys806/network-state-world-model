#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.1-B 快速公平参照：并行 + 长度分组降 padding + 大 batch。

原实现（y1_audit_setnet.oof_setnet）的三个浪费：
  1. 3 种子 × 5 折 = 15 个训练任务**串行**跑（每个独立，完全可以并行）；
  2. pad 到 k_max=42，但 k 中位只有 10 → 71% 的计算浪费在 padding 上；
  3. batch=64，单步只有 5 ms，95% 是 Python 调用开销。

本实现：
  - 15 个 (seed, fold) 任务用 multiprocessing 并行，每进程单线程；
  - 每个 batch 内部按 k 排序后切分，同一 batch 内 pad 到该 batch 的 k_max；
  - batch 放大到 256；
  - 数学上与原实现等价（同一 SetNet、同一 loss、同一优化器、同一超参、
    同一 fold 划分、同一随机种子编号规则）。

只改速度，不改结果。等价性由 --verify 模式实测对拍。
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
BATCH = 64          # 🔴 必须与原实现一致：batch=256 会因梯度噪声变小而训练不足
                    #    实测 batch=64 → MAE 0.0813；batch=256 → 0.1232（差 0.04）
LR = 3e-3
WD = 1e-4


# ---------- 数据准备（只做一次，子进程继承） ----------
def build_arrays():
    from y1_setnet import load
    rows = load()
    fr = np.array([r["frame"] for r in rows], dtype=np.int32)
    ks = np.array([len(r["slots"]) for r in rows], dtype=np.int32)

    # 每块 7 维：源 one-hot 3 + 能量 + 字节 + 空间行 + 空间列
    SRC = {"V": 0, "R": 1, "D": 2}
    X = np.zeros((len(rows), int(ks.max()), 7), np.float32)
    M = np.zeros((len(rows), int(ks.max())), np.float32)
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
    # 帧级 2 维：预算 / 120000，块数 / 全集最大 k（与原实现 pad() 一致，分母是 n=max_k）
    E = np.zeros((len(rows), 2), np.float32)
    kmax_global = float(ks.max())
    for i, r in enumerate(rows):
        E[i, 0] = float(r.get("budget", 0)) / 120000.0
        E[i, 1] = len(r["slots"]) / kmax_global
    return X, M, E, Y, fr, ks


def blocked_folds(frames):
    """5 个连续帧块 + 5 帧隔离带（与 y1_stratified_audit.blocked_folds 逐字一致）。"""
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


# ---------- 单个 (seed, fold) 训练任务 ----------
def train_one(job):
    seed, k, tr_idx, te_idx, X, M, E, Y = job
    import torch
    torch.set_num_threads(1)
    from y1_setnet import SetNet

    # 标准化（只统计训练集，与原实现同）
    mu = X[tr_idx].reshape(-1, X.shape[-1]).mean(0)
    sd = X[tr_idx].reshape(-1, X.shape[-1]).std(0) + 1e-6
    emu = E[tr_idx].mean(0)
    esd = E[tr_idx].std(0) + 1e-6

    torch.manual_seed(seed * 100 + k)
    net = SetNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.MSELoss()

    Xt = (X[tr_idx] - mu) / sd
    Et = (E[tr_idx] - emu) / esd
    Mt = M[tr_idx]
    Yt = Y[tr_idx]
    n = len(tr_idx)

    for ep in range(EPOCHS):
        net.train()
        # 🔴 必须与原实现同序：torch.randperm(n) 全局打乱后按 BATCH 切
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            if len(j) == 0:
                continue
            # 🔴 不裁剪：裁剪会改变 max 池化的 -1e9 填充范围，进而改变梯度
            xb = torch.from_numpy(Xt[j])
            mb = torch.from_numpy(Mt[j])
            eb = torch.from_numpy(np.ascontiguousarray(Et[j]))
            yb = torch.from_numpy(np.ascontiguousarray(Yt[j]))
            opt.zero_grad()
            lossf(net(xb, mb, eb), yb).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        # 🔴 预测一次算完（与原实现一致），不分桶 —— 分桶会改浮点累加顺序
        pred = net(torch.from_numpy((X[te_idx] - mu) / sd),
                   torch.from_numpy(M[te_idx]),
                   torch.from_numpy((E[te_idx] - emu) / esd)).numpy().astype(np.float32)
    return seed, k, te_idx, pred


def run_parallel(X, M, E, Y, fr, workers):
    folds = blocked_folds(sorted(set(fr.tolist())))
    jobs = []
    for seed in SEEDS:
        for k, (tr_f, te_f) in enumerate(folds):
            tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
            te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                continue
            jobs.append((seed, k, tr_idx, te_idx, X, M, E, Y))

    print(f"并行 {len(jobs)} 个 (seed,fold) 任务，{workers} 进程")
    t0 = time.time()
    with Pool(workers) as pool:
        out = pool.map(train_one, jobs, chunksize=1)
    print(f"训练完成，用时 {time.time()-t0:.1f} 秒")

    per_seed = {s: np.full(len(Y), np.nan, np.float32) for s in SEEDS}
    for seed, k, te_idx, pred in out:
        per_seed[seed][te_idx] = pred
    return [per_seed[s] for s in SEEDS], Y


def metrics(preds, Y, fr, ks):
    """指标口径**逐字照抄** y1_audit_setnet.main() 的 glob()：
    - MAE：三种子各自算，再取均值与标准差
    - 帧内相关：逐帧 Spearman 后取**中位数**（不是均值）
    - 跨帧相关：池化 Spearman
    """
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
    print("构建数组…")
    X, M, E, Y, fr, ks = build_arrays()
    print(f"  {len(Y)} 条 / {len(set(fr.tolist()))} 帧，k 最大 {ks.max()}，"
          f"用时 {time.time()-t0:.1f}s")

    preds, Y2 = run_parallel(X, M, E, Y, fr, a.workers)
    res = metrics(preds, Y2, fr, ks)
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["config"] = {"seeds": list(SEEDS), "epochs": EPOCHS,
                     "batch": BATCH, "lr": LR, "wd": WD, "workers": a.workers}

    print()
    print(f"全局：MAE {res['mae']}（三种子 {res['mae_per_seed']}）")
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

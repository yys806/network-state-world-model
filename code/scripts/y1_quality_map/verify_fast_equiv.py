#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""等价性对拍：快版 vs 原版，同一 (seed, fold) 逐位比预测值。

原版慢在串行 + 全量 pad，这里只跑**一个** (seed=0, fold=0)，
用原版代码路径（pad/SetNet/oof 的循环结构）与快版路径分别算，比预测差异。

判定：
  max|Δpred| < 1e-4  → 等价（只是快慢不同）
  否则               → 不等价，必须找出差异源，不许当基准用
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(8)

import y13b_fast_ref as F
from y1_setnet import SetNet, load, pad
from y1_stratified_audit import blocked_folds as orig_folds

SEED, FOLD = 0, 0


def run_orig(rows, folds):
    """完全照抄 y1_audit_setnet.oof_setnet 的单 (seed,fold) 路径。"""
    X, M, E, Y = pad(rows)
    fr = np.array([r["frame"] for r in rows])
    tr_f, te_f = folds[FOLD]
    tr = np.array([f in tr_f for f in fr])
    te = np.array([f in te_f for f in fr])
    mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
    torch.manual_seed(SEED * 100 + FOLD)
    net = SetNet()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()
    xt = torch.from_numpy((X[tr] - mu) / sd)
    mt = torch.from_numpy(M[tr])
    et = torch.from_numpy((E[tr] - emu) / esd)
    yt = torch.from_numpy(Y[tr])
    n = int(tr.sum())
    for _ in range(220):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            j = perm[i:i + 64]
            opt.zero_grad()
            lossf(net(xt[j], mt[j], et[j]), yt[j]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = net(torch.from_numpy((X[te] - mu) / sd),
                torch.from_numpy(M[te]),
                torch.from_numpy((E[te] - emu) / esd)).numpy()
    # 返回测试集在 rows 中的**全局索引**（不是布尔掩码）
    te_global = np.where(te)[0]
    return p, Y[te], te_global


def run_fast(X, M, E, Y, fr):
    folds = F.blocked_folds(sorted(set(fr.tolist())))
    tr_f, te_f = folds[FOLD]
    tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
    te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
    _, _, te_idx2, pred = F.train_one((SEED, FOLD, tr_idx, te_idx, X, M, E, Y))
    return pred, Y[te_idx2], te_idx2


def main():
    print("加载数据（原版路径）…")
    rows = load()
    folds = orig_folds(sorted(set({r["frame"] for r in rows})))
    print(f"  {len(rows)} 条，fold 数 {len(folds)}，每折测试帧数 "
          f"{[len(t) for _, t in folds]}")

    print("\n[1/3] 原版路径（batch=64，全量 pad）…")
    p_orig, y_orig, te_orig = run_orig(rows, folds)
    print(f"  fold0 测试 {len(p_orig)} 条，MAE {np.abs(p_orig-y_orig).mean():.4f}")

    print("\n[2/3] 快版路径（batch=256，批内裁剪）…")
    X, M, E, Y, fr, ks = F.build_arrays()
    p_fast, y_fast, te_fast = run_fast(X, M, E, Y, fr)
    print(f"  fold0 测试 {len(p_fast)} 条，MAE {np.abs(p_fast-y_fast).mean():.4f}")

    print("\n[3/3] 对拍")
    same_idx = np.array_equal(np.sort(te_orig), np.sort(te_fast))
    print(f"  测试集索引一致: {same_idx}")
    if not same_idx:
        print(f"  ⚠️ 索引不一致：orig {len(te_orig)} vs fast {len(te_fast)}")
        return 1

    # 按索引对齐
    order_o = np.argsort(te_orig)
    order_f = np.argsort(te_fast)
    d = np.abs(p_orig[order_o] - p_fast[order_f])
    print(f"  max|Δpred| = {d.max():.6f}")
    print(f"  mean|Δpred| = {d.mean():.6f}")
    print(f"  Y 一致: {np.allclose(y_orig[order_o], y_fast[order_f])}")
    print(f"  MAE 差 = {abs(np.abs(p_orig-y_orig).mean()-np.abs(p_fast-y_fast).mean()):.6f}")

    if d.max() < 1e-4:
        print("\n✅ 等价（差异仅来自浮点累加顺序）")
        return 0
    print("\n❌ 不等价，必须找出差异源")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

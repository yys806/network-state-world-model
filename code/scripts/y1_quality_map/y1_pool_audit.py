#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.6 按两家评审意见补两样（0 元，本机）：
 ① **相对覆盖特征**：只选了什么、不知道没选多少 → 召回不可识别。
    用"该帧所有标签行 slots 的并集"近似候选池 V，算 energy(S)/energy(V)、
    bytes(S)/bytes(V)、去重网格覆盖率、跨源重叠格数。
 ② **成对准确率**：同帧内"只差一块"的两行，预测的差值符号是否与真值一致
    （我们的最优解多是"删 1–3 块"，所以这是最贴近决策的检验）。

同时保持 blocked CV + 5 帧隔离带 + 3 种子（C48 口径）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, load  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_audit_pool.json"
SEEDS = (0, 1, 2)
EMBARGO = 5
NBLOCK = 5
SRC = {"V": 0, "R": 1, "D": 2}


def pool_stats(rows):
    """每帧的近似候选池：该帧所有标签行 slots 的并集。"""
    byframe = defaultdict(dict)
    for r in rows:
        for s in r["slots"]:
            byframe[r["frame"]][tuple(s[:4])] = s
    out = {}
    for f, d in byframe.items():
        energy = sum(float(s[4]) for s in d.values())
        byt = sum(int(s[5]) for s in d.values())
        cells = {(s[2], s[3]) for s in d.values()}
        # 跨源重叠：同一 (row,col) 上出现多个源
        cell_src = defaultdict(set)
        for s in d.values():
            cell_src[(s[2], s[3])].add(str(s[0]))
        overlap = sum(1 for v in cell_src.values() if len(v) > 1)
        out[f] = {"energy": max(energy, 1e-9), "bytes": max(byt, 1),
                  "cells": max(len(cells), 1), "overlap": overlap, "n_tiles": len(d)}
    return out


def feats(r, pool):
    """每块 7 维（与训练一致）+ 行级 6 维（新增覆盖特征）。"""
    slots = r["slots"]
    srcs = [str(s[0]) for s in slots]
    energy = np.array([float(s[4]) for s in slots], float)
    byt = np.array([int(s[5]) for s in slots], float)
    cnt = [srcs.count(lab) for lab in ("V", "R", "D")]
    p = pool[r["frame"]]
    cells = {(s[2], s[3]) for s in slots}
    e_sum = float(energy.sum())
    row = [len(slots), float(r["bytes"]), float(r["bytes"]) / float(r["budget"]),
           float(len(set(srcs))), e_sum, float(energy.mean()),
           float(np.percentile(energy, 95)), float(energy.max()),
           float(np.sort(energy)[::-1][:3].sum()),
           float(np.sort(energy)[::-1][:3].sum() / max(e_sum, 1e-9)),
           *[float(c) for c in cnt],
           # 新增：相对覆盖
           e_sum / p["energy"], byt.sum() / p["bytes"],
           len(cells) / p["cells"], float(p["overlap"]) / max(p["n_tiles"], 1),
           float(p["n_tiles"]) / 225.0, float(len(cells))]
    return np.array(row, np.float32)


def build(rows, pool):
    X = np.stack([feats(r, pool) for r in rows])
    Y = np.array([float(r["soft_f1"]) for r in rows], np.float32)
    return X, Y


def blocked_folds(frames, n_block=NBLOCK, embargo=EMBARGO):
    fs = sorted(frames)
    size = int(np.ceil(len(fs) / n_block))
    out = []
    for b in range(n_block):
        blk = set(fs[b * size:(b + 1) * size])
        if not blk:
            continue
        lo, hi = min(blk), max(blk)
        out.append((set(f for f in fs if f < lo - embargo or f > hi + embargo), blk))
    return out


def pair_accuracy(rows, pred, idx):
    """同帧内"块集只差一块"的两行，预测差值符号是否与真值一致。"""
    byframe = defaultdict(list)
    for i, r in enumerate(rows):
        byframe[r["frame"]].append(i)
    agree = total = 0
    for f, ids in byframe.items():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ia, ib = ids[a], ids[b]
                sa = {tuple(s[:4]) for s in rows[ia]["slots"]}
                sb = {tuple(s[:4]) for s in rows[ib]["slots"]}
                if len(sa ^ sb) != 2 or len(sa) == len(sb):
                    continue          # 只要"差一块且块数不同"
                dy = rows[ia]["soft_f1"] - rows[ib]["soft_f1"]
                dp = pred[ia] - pred[ib]
                if abs(dy) < 1e-9 or abs(dp) < 1e-12:
                    continue
                total += 1
                agree += int(np.sign(dy) == np.sign(dp))
    return {"n_pairs": total, "sign_agreement": round(agree / total, 4) if total else None}


class MLP(nn.Module):
    """表格特征的 MLP（覆盖特征需要行级交互，纯 DeepSets 吃不到）。"""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main() -> int:
    torch.set_num_threads(2)
    rows = load()
    pool = pool_stats(rows)
    X, Y = build(rows, pool)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    fr = np.array([r["frame"] for r in rows])
    frames = sorted(set(fr.tolist()))
    folds = blocked_folds(frames)
    print(f"样本 {len(rows)} / 帧 {len(frames)} / 特征 {X.shape[1]} 维（含 6 维覆盖）")

    def run(model_cls, use_pool):
        per_seed = []
        for seed in SEEDS:
            oof = np.full(len(Y), np.nan)
            for k, (tr_f, te_f) in enumerate(folds):
                tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                torch.manual_seed(seed * 100 + k)
                m = model_cls()
                opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
                lossf = nn.MSELoss()
                xt = torch.from_numpy(Xn[tr]); yt = torch.from_numpy(Y[tr])
                n = int(tr.sum())
                for _ in range(220):
                    m.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 64):
                        idx = perm[i:i + 64]
                        opt.zero_grad()
                        lossf(m(xt[idx]), yt[idx]).backward()
                        opt.step()
                m.eval()
                with torch.no_grad():
                    oof[te] = m(torch.from_numpy(Xn[te])).numpy()
            ok = np.isfinite(oof)
            sub = [r for r, o in zip(rows, ok) if o]
            y = Y[ok]; p = oof[ok]; f_ = fr[ok]
            from scipy.stats import spearmanr
            within = [float(spearmanr(p[f_ == f], y[f_ == f]).statistic)
                      for f in np.unique(f_) if np.ptp(p[f_ == f]) > 0 and np.ptp(y[f_ == f]) > 0]
            # 同预算 Top-1
            reg, hit = [], []
            lay = np.array([str(r["layer"]) for r in sub])
            for f in np.unique(f_):
                for L in np.unique(lay):
                    m_ = (f_ == f) & (lay == L)
                    if m_.sum() < 2 or np.ptp(y[m_]) == 0:
                        continue
                    best = float(y[m_].max()); pick = float(y[m_][int(np.argmax(p[m_]))])
                    reg.append(best - pick); hit.append(1.0 if pick >= best - 1e-9 else 0.0)
            pa = pair_accuracy(sub, p, None)
            per_seed.append({"seed": seed,
                             "frame_spearman": round(float(np.median(within)), 4),
                             "mae": round(float(np.abs(p - y).mean()), 4),
                             "top1_regret": round(float(np.mean(reg)), 4) if reg else None,
                             "top1_hit": round(float(np.mean(hit)), 4) if hit else None,
                             "pair_sign_agreement": pa["sign_agreement"],
                             "pair_n": pa["n_pairs"]})
            print(f"  seed {seed}: {per_seed[-1]}", flush=True)
        return per_seed

    res = {"n_rows": len(rows), "n_frames": len(frames), "n_features": int(X.shape[1]),
           "with_pool_features": run(lambda: MLP(X.shape[1]), True)}
    # 对照：只用前 13 维（无覆盖特征）
    X_old = X[:, :13]
    mu2, sd2 = X_old.mean(0), X_old.std(0) + 1e-6
    Xn_backup = Xn
    Xn = (X_old - mu2) / sd2
    res["without_pool_features"] = run(lambda: MLP(13), False)
    Xn = Xn_backup

    def agg(key, tag):
        v = [s[key] for s in res[tag] if s[key] is not None]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} if v else None

    res["summary"] = {
        tag: {k: agg(k, tag) for k in ("frame_spearman", "mae", "top1_regret",
                                       "top1_hit", "pair_sign_agreement")}
        for tag in ("with_pool_features", "without_pool_features")}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

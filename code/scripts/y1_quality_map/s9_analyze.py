# -*- coding: utf-8 -*-
"""S9 主跑分析：候选特征 → GBDT，对照裸能量，判可学性与 oracle 恢复率。

输入：results/s9/main_m1.json（每行一个候选：frame/layer/kind/k/bytes/gt/tp/fp/soft_f1/slots）
切分：帧序 5 折连续时间块 + 30 帧隔离带（同 0.9.9 协议）
指标：池化成对一致率（同帧内任意两候选的 F1 序是否押对，平局记 0.5）、逐帧 ρ 中位、
      oracle 恢复率、与裸能量基线的配对差。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/main_m1.json")
OUT = PATH.replace(".json", "_analysis.json")
LAYERS = ("20k", "60k", "120k", "inf")


def feats(row):
    s = row.get("slots") or []
    src = [x[0] for x in s]
    cells = {(x[1], x[2], x[3]) for x in s}
    return {
        "k": row["k"], "bytes": row["bytes"], "gt": row["gt"],
        "n_D": src.count("D"), "n_R": src.count("R"), "n_V": src.count("V"),
        "cells": len(cells), "dup_cells": len(s) - len(cells),
        "bytes_per_block": row["bytes"] / max(1, row["k"]),
    }


def pairwise_concordance(pred, true):
    """同帧内任意两候选，排序一致记 1、反向记 0、平局记 0.5。"""
    n = len(pred)
    if n < 2:
        return None
    num = den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dt = true[i] - true[j]
            dp = pred[i] - pred[j]
            if dt == 0:
                continue
            den += 1
            if dp == 0:
                num += 0.5
            elif (dt > 0) == (dp > 0):
                num += 1
    return None if den == 0 else num / den


def spearman(a, b):
    n = len(a)
    if n < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return None if d == 0 else float((ra * rb).sum() / d)


def main():
    d = json.load(open(PATH, encoding="utf-8"))
    rows = [r for r in d["rows"] if "soft_f1" in r]
    print("可用候选行", len(rows), "/", len(d["rows"]), " 前向", d["meta"]["forwards"])
    frames = sorted({r["frame"] for r in rows})

    # 每帧每层的 greedy 基线
    base = {}
    for r in rows:
        if r["kind"] == "greedy":
            base[(r["frame"], r["layer"])] = r["soft_f1"]

    # ---- 1. 描述：各层 oracle 空间 ----
    print("\n=== 各层 oracle − greedy（soft F1）===")
    stat = {}
    for L in LAYERS:
        gaps = []
        for f in frames:
            g = [r for r in rows if r["frame"] == f and r["layer"] == L]
            b = base.get((f, L))
            if not g or b is None:
                continue
            gaps.append(max(x["soft_f1"] for x in g) - b)
        if gaps:
            stat[L] = {"n": len(gaps), "mean": round(float(np.mean(gaps)), 4),
                       "median": round(float(np.median(gaps)), 4),
                       "pos_frac": round(float(np.mean([g > 0 for g in gaps])), 3)}
            print(f"  {L:<5} n={len(gaps)} mean={np.mean(gaps):+.4f} median={np.median(gaps):+.4f} "
                  f"帧占比>0={np.mean([g > 0 for g in gaps]):.2f}")

    # ---- 2. 裸能量基线（k 越大越好 + 字节越多越好） vs 平局 ----
    print("\n=== 裸能量基线一致率（同帧内，按 k 与 bytes 排序）===")
    for key in ("k", "bytes"):
        cs = []
        for f in frames:
            g = [r for r in rows if r["frame"] == f]
            c = pairwise_concordance([x[key] for x in g], [x["soft_f1"] for x in g])
            if c is not None:
                cs.append(c)
        print(f"  按 {key:<6} 池化一致率中位={np.median(cs):.3f} 均值={np.mean(cs):.3f}")

    # ---- 3. GBDT（5 折连续时间块 + 30 帧隔离带）----
    try:
        from sklearn.ensemble import GradientBoostingRegressor
    except Exception as e:
        print("sklearn 不可用:", e)
        return
    X, y, fidx = [], [], []
    for r in rows:
        f = feats(r)
        X.append([f["k"], f["bytes"], f["n_D"], f["n_R"], f["n_V"], f["cells"],
                  f["dup_cells"], f["bytes_per_block"], 1 if r["layer"] == "inf" else 0,
                  1 if r["layer"] == "60k" else 0, 1 if r["layer"] == "120k" else 0])
        y.append(r["soft_f1"]); fidx.append(r["frame"])
    X = np.array(X, float); y = np.array(y, float); fidx = np.array(fidx)
    uf = sorted(set(fidx.tolist()))
    k = 5
    folds = [set(uf[i::k]) for i in range(k)]
    pred = np.full(len(y), np.nan)
    for i, te in enumerate(folds):
        tr_mask = np.array([f not in te for f in fidx])
        before = {f for f in uf if f < min(te)}; after = {f for f in uf if f > max(te)}
        m = np.array([(f in before and f <= max(before) - 30) or (f in after and f >= min(after) + 30)
                      for f in fidx])
        m = m & tr_mask
        if m.sum() < 50:
            m = tr_mask
        g = GradientBoostingRegressor(max_depth=4, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=0)
        g.fit(X[m], y[m])
        pred[~m & tr_mask] = np.nan
        te_mask = np.array([f in te for f in fidx])
        pred[te_mask] = g.predict(X[te_mask])

    ok = ~np.isnan(pred)
    layers = np.array([r["layer"] for r in rows])
    cs_model, cs_k, rec = [], [], []
    for f in uf:
        m = ok & (fidx == f)
        if m.sum() < 2:
            continue
        t = y[m]
        c1 = pairwise_concordance(pred[m], t); c2 = pairwise_concordance(X[m][:, 0], t)
        if c1 is not None:
            cs_model.append(c1)
        if c2 is not None:
            cs_k.append(c2)
        # 每层分别算 oracle 恢复率：同层内 pick 与 best 的 F1 差 / oracle 空间
        for L in LAYERS:
            mm = m & (layers == L)
            if mm.sum() < 2:
                continue
            b = base.get((f, L))
            if b is None:
                continue
            tl = y[mm]; pl = pred[mm]
            best_true = float(np.max(tl)); pick = float(tl[int(np.argmax(pl))])
            if best_true - b > 1e-6:
                rec.append((pick - b) / (best_true - b))
    out = {"path": PATH, "n_rows": int(len(rows)), "frames": len(frames),
           "layer_gap": stat,
           "concordance_model_median": round(float(np.median(cs_model)), 3) if cs_model else None,
           "concordance_model_mean": round(float(np.mean(cs_model)), 3) if cs_model else None,
           "concordance_k_median": round(float(np.median(cs_k)), 3) if cs_k else None,
           "oracle_recovery_median": round(float(np.median(rec)), 3) if rec else None}
    print("\n=== GBDT ===")
    print(f"  池化一致率 模型 中位={out['concordance_model_median']} 均值={out['concordance_model_mean']} | "
          f"裸 k 中位={out['concordance_k_median']}")
    print(f"  oracle 恢复率 中位={out['oracle_recovery_median']}")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT)


if __name__ == "__main__":
    main()

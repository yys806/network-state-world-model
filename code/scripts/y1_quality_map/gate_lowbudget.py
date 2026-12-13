#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 3.0.3 低预算选块上界：分析与三道关（本地可跑，无需 GPU）

输入：qmap_lowbudget.py 产出的 qbXX.json（rows 含 frame/arm/soft/used/k/gt/tp/fp/overlap/blocks）
输出：终端报告 + 同目录 <name>_gates.json

三道关（判据见 record/3.0.3--低预算选块上界-规格.md）：
  关零 灵敏度：mean(F1_G) − mean(F1_A) ≥ 0.03，否则度量无效、不下结论
  关一 天花板：帧内最优 − G 的 mean Δ，95% bootstrap CI 下界 >0.01 且中位 ≥0.02 → 有空间
  关二 可学性：前 120 帧训练、后 120 帧留出，非能量特征预测样本残差，留出 R² ≥0.05
用法：
  python gate_lowbudget.py qb60.json
"""
import json
import sys

import numpy as np


def boot_ci(x, n=5000, seed=20261202, lo=2.5, hi=97.5):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, lo)), float(np.percentile(m, hi))


def main(path):
    D = json.load(open(path, encoding="utf-8"))
    rows = D["rows"]
    budget = D.get("budget", 61440)
    frames = sorted({r["frame"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault(r["frame"], {}).setdefault(r["arm"], []).append(r)

    print(f"== 数据 ==\n帧 {len(frames)}  预算 {budget/1024:.0f} kB  行 {len(rows)}")
    arms = ["EGO", "G", "R30", "R60", "A", "FULL"]
    print(f"{'臂':6s} {'n':>5s} {'软F1均值':>9s} {'软F1标准差':>10s} {'块数':>6s} {'字节kB':>8s} {'与G重叠':>8s}")
    stat = {}
    for a in arms:
        v = [r for f in frames for r in by[f].get(a, [])]
        if not v:
            continue
        sf = np.array([r["soft"] for r in v])
        kb = np.array([r["used"] for r in v]) / 1024
        kk = np.array([r["k"] for r in v])
        ov = np.array([r["overlap"] for r in v])
        stat[a] = dict(n=len(v), mean=float(sf.mean()), std=float(sf.std()),
                       k=float(kk.mean()), kb=float(kb.mean()), ov=float(ov.mean()))
        print(f"{a:6s} {len(v):5d} {sf.mean():9.4f} {sf.std():10.4f} {kk.mean():6.1f} {kb.mean():8.1f} {ov.mean():8.3f}")

    # ---------- 结构检查（防静默失效） ----------
    print("\n== 结构检查 ==")
    dup = 0
    for f in frames:
        for r in by[f].get("G", []) + by[f].get("R30", []) + by[f].get("R60", []):
            ks = [(b[0], b[1], b[2]) for b in r["blocks"]]
            dup += len(ks) - len(set(ks))
    print(f"重复块计数（应为 0）: {dup}")
    kb = {a: stat[a]["kb"] for a in stat if a not in ("EGO", "FULL")}
    if kb:
        spread = max(kb.values()) - min(kb.values())
        print(f"各臂平均字节跨度: {spread:.1f} kB（应 < 5 kB，否则字节未对齐）")

    # ---------- 关零：灵敏度 ----------
    print("\n== 关零 · 灵敏度 ==")
    g = [np.mean([r["soft"] for r in by[f]["G"]]) for f in frames if "G" in by[f]]
    a_ = [np.mean([r["soft"] for r in by[f]["A"]]) for f in frames if "A" in by[f]]
    d = np.array(g) - np.array(a_)
    lo, hi = boot_ci(d)
    passed0 = float(d.mean()) >= 0.03
    print(f"F1_G − F1_A = {d.mean():+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  门槛 ≥0.03 → {'通过' if passed0 else '不通过'}")

    # ---------- 关一：天花板 ----------
    print("\n== 关一 · 天花板 ==")
    deltas, oracles = [], []
    for f in frames:
        if "G" not in by[f]:
            continue
        g1 = np.mean([r["soft"] for r in by[f]["G"]])
        allv = [r["soft"] for r in by[f].get("R30", []) + by[f].get("R60", []) + by[f].get("A", [])]
        if not allv:
            continue
        deltas.append(max(allv) - g1)
        oracles.append(np.mean(allv) - g1)
    deltas = np.array(deltas)
    lo1, hi1 = boot_ci(deltas)
    space = (lo1 > 0.01) and (float(np.median(deltas)) >= 0.02)
    dead = hi1 < 0.01
    print(f"帧内最优 − G: mean {deltas.mean():+.4f} 中位 {np.median(deltas):+.4f} 95%CI [{lo1:+.4f}, {hi1:+.4f}]")
    print(f"判定: {'有空间' if space else ('判死' if dead else '弱信号（不立项，记上界）')}")

    # ---------- 关二：可学性 ----------
    print("\n== 关二 · 可学性 ==")
    recs = []
    for f in frames:
        if "G" not in by[f]:
            continue
        g1 = np.mean([r["soft"] for r in by[f]["G"]])
        for arm in ("R30", "R60"):
            for r in by[f].get(arm, []):
                e = np.mean([b[3] for b in r["blocks"]]) if r["blocks"] else 0.0
                k = len(r["blocks"]) or 1
                rows_ = [b[1] for b in r["blocks"]]
                cols_ = [b[2] for b in r["blocks"]]
                recs.append(dict(frame=f, y=r["soft"] - g1, e=e, k=k,
                                 lay=np.mean([b[0] for b in r["blocks"]]),
                                 rw=np.std(rows_) if len(rows_) > 1 else 0.0,
                                 cw=np.std(cols_) if len(cols_) > 1 else 0.0,
                                 byte=r["used"] / 1024,
                                 ov=r["overlap"]))
    if not recs:
        print("无 R30/R60 样本，跳过")
    else:
        X = np.array([[r["e"], r["k"], r["lay"], r["rw"], r["cw"], r["byte"]] for r in recs])
        y = np.array([r["y"] for r in recs])
        fr = np.array([r["frame"] for r in recs])
        cut = np.median(frames)
        tr, te = fr <= cut, fr > cut
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr_, Xte_ = (Xtr - mu) / sd, (Xte - mu) / sd
        A = np.c_[np.ones(len(Xtr_)), Xtr_]
        w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ ytr)
        pred = np.c_[np.ones(len(Xte_)), Xte_] @ w
        ss_res = float(((yte - pred) ** 2).sum())
        ss_tot = float(((yte - yte.mean()) ** 2).sum()) + 1e-12
        r2 = 1 - ss_res / ss_tot
        print(f"留出帧 {te.sum()} 条  线性 R² = {r2:+.4f}（门槛 ≥0.05）")
        if len(yte) > 2:
            print(f"留出集: 最优可达 {yte.max():+.4f}  均可达 {yte.mean():+.4f}")

    out = dict(budget=budget, frames=len(frames), arms=stat,
               gate0=dict(diff=float(d.mean()), lo=lo, hi=hi, passed=bool(passed0)),
               gate1=dict(mean=float(deltas.mean()), median=float(np.median(deltas)),
                          lo=lo1, hi=hi1, space=bool(space), dead=bool(dead)),
               gate2=dict(r2=float(r2) if recs else None))
    p = path.rsplit(".", 1)[0] + "_gates.json"
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n结果写入 {p}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qb60.json")

# -*- coding: utf-8 -*-
"""2.1.3 特征补齐重训（v2：稳指标）——同一批候选，只换特征。

指标（都不含趋零除法）：
  concordance 同帧池化成对一致率；hit_rate 模型选中==oracle 的比例；
  gain_vs_greedy 模型选中相对同层贪心的 F1 增益；regret oracle 与模型选中之差。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

PATH = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/main_m2.json")
OUT = PATH.replace(".json", "_feat.json")
LAYERS = ("20k", "60k", "120k", "inf")


def base_feats(r):
    s = r.get("slots") or []
    src = [x[0] for x in s]
    cells = {(x[1], x[2], x[3]) for x in s}
    return [r["k"], r["bytes"], r["gt"], src.count("D"), src.count("R"), src.count("V"),
            len(cells), len(s) - len(cells), r["bytes"] / max(1, r["k"]),
            1 if r["layer"] == "inf" else 0, 1 if r["layer"] == "60k" else 0, 1 if r["layer"] == "120k" else 0]


def aug_feats(r, fs):
    s = r.get("slots") or []
    cells = {}
    for _, rr, bh, bw in s:
        cells.setdefault((bh, bw), set()).add(rr)
    cross = sum(1 for v in cells.values() if len(v) > 1)
    n_rows = len({x[1] for x in s})
    n_src = len({x[0] for x in s})
    gt = max(1, r["gt"])
    kp = fs["k"][r["frame"]].get(r["k"], 0.5)
    bp = fs["bytes"][r["frame"]].get(r["bytes"], 0.5)
    return base_feats(r) + [cross, n_rows, n_src, cross / max(1, len(cells)), len(cells) / gt, kp, bp]


def conc(pred, true):
    n = len(pred)
    if n < 2:
        return None
    num = den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dt = true[i] - true[j]
            if dt == 0:
                continue
            dp = pred[i] - pred[j]
            den += 1
            num += 0.5 if dp == 0 else (1.0 if (dt > 0) == (dp > 0) else 0.0)
    return None if den == 0 else num / den


def main():
    d = json.load(open(PATH, encoding="utf-8"))
    rows = [r for r in d["rows"] if "soft_f1" in r]
    frames = sorted({r["frame"] for r in rows})
    fs = {"k": {}, "bytes": {}}
    for f in frames:
        g = [r for r in rows if r["frame"] == f]
        ks = sorted({r["k"] for r in g}); bs = sorted({r["bytes"] for r in g})
        fs["k"][f] = {v: i / max(1, len(ks) - 1) for i, v in enumerate(ks)}
        fs["bytes"][f] = {v: i / max(1, len(bs) - 1) for i, v in enumerate(bs)}

    y = np.array([r["soft_f1"] for r in rows], float)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    folds = [set(frames[i::5]) for i in range(5)]

    def run(name, X):
        pred = np.full(len(y), np.nan)
        for te in folds:
            te_mask = np.array([f in te for f in fidx])
            tr = ~te_mask
            if tr.sum() < 50:
                continue
            g = GradientBoostingRegressor(max_depth=4, n_estimators=300, learning_rate=0.05,
                                          subsample=0.8, random_state=0)
            g.fit(X[tr], y[tr])
            pred[te_mask] = g.predict(X[te_mask])
        ok = ~np.isnan(pred)
        cs, hits, gains, regs = [], [], [], []
        for f in frames:
            m = ok & (fidx == f)
            if m.sum() < 2:
                continue
            c = conc(pred[m], y[m])
            if c is not None:
                cs.append(c)
            for L in LAYERS:
                mm = m & (layers == L)
                b = base.get((f, L))
                if b is None or mm.sum() < 2:
                    continue
                tl = y[mm]; pl = pred[mm]
                ip, io = int(np.argmax(pl)), int(np.argmax(tl))
                hits.append(1.0 if ip == io else 0.0)
                gains.append(float(tl[ip]) - b)
                regs.append(float(tl[io]) - float(tl[ip]))
        res = {"n_feat": int(X.shape[1]), "concordance_median": round(float(np.median(cs)), 3),
               "hit_rate": round(float(np.mean(hits)), 3), "gain_vs_greedy": round(float(np.mean(gains)), 4),
               "regret": round(float(np.mean(regs)), 4), "cells": len(hits)}
        print(f"{name:<6} {res}")
        return res, pred

    rb, pb = run("base", np.array([base_feats(r) for r in rows], float))
    ra, pa = run("aug", np.array([aug_feats(r, fs) for r in rows], float))

    pair = []
    for f in frames:
        m = (~np.isnan(pa)) & (~np.isnan(pb)) & (fidx == f)
        if m.sum() < 2:
            continue
        ga, gb = [], []
        for L in LAYERS:
            mm = m & (layers == L)
            b = base.get((f, L))
            if b is None or mm.sum() < 2:
                continue
            ga.append(float(y[mm][int(np.argmax(pa[mm]))]) - b)
            gb.append(float(y[mm][int(np.argmax(pb[mm]))]) - b)
        if ga:
            pair.append(np.mean(ga) - np.mean(gb))
    print(f"逐帧增益差 均值 {np.mean(pair):+.4f} 提升帧占比 {np.mean([x>0 for x in pair]):.2f}")
    out = {"base": rb, "aug": ra, "paired_gain_diff": round(float(np.mean(pair)), 4),
           "pairs_improved": round(float(np.mean([x > 0 for x in pair])), 3),
           "verdict": "aug_pass" if (ra["regret"] <= rb["regret"] and ra["concordance_median"] >= 0.851) else "aug_fail"}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("判定", out["verdict"], "→", OUT)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""2.1.9 补充：输入对齐消融（Claude 评审要求）。

GBDT 用与集合网相同的块序列信息（只有汇总统计量：mean/max/std/分位/源占比/格占用），
若它也能到 66% → 「表征不足」的说法不成立，瓶颈是信息本身而不是 GBDT 的特征工程。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

PATH = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/main_200x28.json")
OUT = PATH.replace(".json", "_align_x2_blockcv.json")
LAYERS = ("20k", "60k", "120k", "inf")


def feats(r, scale):
    s = r["slots"] or []
    if not s:
        return [0.0] * 40
    e = np.array([x[4] / scale for x in s], float)
    b = np.array([x[5] for x in s], float)
    src = [x[0] for x in s]
    cells = {(x[1], x[2], x[3]) for x in s}
    k = len(s)
    em, ex, es, p90 = float(np.mean(e)), float(np.max(e)), float(np.std(e)), float(np.percentile(e, 90))
    bm, bx = float(b.mean()), float(np.log1p(b.max()))
    fv, fr, fd = src.count("V") / k, src.count("R") / k, src.count("D") / k
    occ = len(cells) / k
    mbh, mbw = float(np.mean([x[2] for x in s])), float(np.mean([x[3] for x in s]))
    sbh, sbw = float(np.std([x[2] for x in s])), float(np.std([x[3] for x in s]))
    lk, lbz = np.log1p(k), np.log1p(b.sum())
    l_inf = 1.0 if r["layer"] == "inf" else 0.0
    l_60 = 1.0 if r["layer"] == "60k" else 0.0
    l_120 = 1.0 if r["layer"] == "120k" else 0.0
    base = [lk, lbz, em, ex, es, p90, bm, bx, fv, fr, fd, occ, mbh, mbw, sbh, sbw, l_inf, l_60, l_120, float(r["gt"])]
    inter = [em * bm, ex * bx, es * lk, es * occ, em * fv, em * fr, em * fd,
             occ * k, occ * b.sum(), lk * lbz, mbh * mbw, sbh * sbw,
             bm * fd, bm * fv, p90 * k, ex / max(1e-6, em),
             l_inf * em, l_60 * em, l_120 * em, float(r["gt"]) * em]
    return base + inter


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
    scale = {}
    for f in frames:
        es = [x[4] for r in rows if r["frame"] == f for x in (r.get("slots") or []) if len(x) > 4]
        scale[f] = float(np.percentile(es, 95)) if es else 1.0

    y = np.array([r["soft_f1"] for r in rows], float)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    X = np.array([feats(r, scale[r["frame"]]) for r in rows], float)
    # 连续帧块 5 折（Claude 指出的泄漏检验）：每折 40 连续帧
    n = len(frames)
    step = n // 5
    folds = [set(frames[k * step:(k + 1) * step]) for k in range(5)]
    pred = np.full(len(y), np.nan)
    for te in folds:
        te_m = np.array([f in te for f in fidx])
        g = GradientBoostingRegressor(max_depth=4, n_estimators=300, learning_rate=0.05,
                                      subsample=0.8, random_state=0)
        g.fit(X[~te_m], y[~te_m])
        pred[te_m] = g.predict(X[te_m])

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
            tl, pl = y[mm], pred[mm]
            ip, io = int(np.argmax(pl)), int(np.argmax(tl))
            hits.append(1.0 if ip == io else 0.0)
            gains.append(float(tl[ip]) - b)
            regs.append(float(tl[io]) - float(tl[ip]))
    gain, regret = float(np.mean(gains)), float(np.mean(regs))
    res = {"model": "GBDT-对齐+交叉项(40维)，连续帧块5折", "concordance": round(float(np.median(cs)), 3),
           "hit_rate": round(float(np.mean(hits)), 3), "gain": round(gain, 4),
           "regret": round(regret, 4), "capture": round(gain / (gain + regret), 3)}
    print(json.dumps(res, ensure_ascii=False))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

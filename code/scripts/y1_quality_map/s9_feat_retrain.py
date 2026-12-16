# -*- coding: utf-8 -*-
"""2.1.3 特征补齐重训：同一批候选（main_m2.json），只换特征，看 oracle 恢复率能否过 0.80。

用法：python s9_feat_retrain.py [main_m2.json]
输出：各特征组的 一致率 / oracle 恢复率 / 逐帧配对差；JSON 落到同目录。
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
    return [r["k"], r["bytes"], r["gt"], src.count("D"), src.count("R"), src.count("V"),
            len({(x[1], x[2], x[3]) for x in s}), len(s) - len({(x[1], x[2], x[3]) for x in s}),
            r["bytes"] / max(1, r["k"]),
            1 if r["layer"] == "inf" else 0, 1 if r["layer"] == "60k" else 0, 1 if r["layer"] == "120k" else 0]


def aug_feats(r, frame_stats):
    s = r.get("slots") or []
    cells = {}
    for _, rr, bh, bw in s:
        cells.setdefault((bh, bw), set()).add(rr)
    cross = sum(1 for v in cells.values() if len(v) > 1)
    n_rows = len({x[1] for x in s})
    n_src = len({x[0] for x in s})
    gt = max(1, r["gt"])
    kp = frame_stats["k"][r["frame"]].get(r["k"], 0.5)
    bp = frame_stats["bytes"][r["frame"]].get(r["bytes"], 0.5)
    bmax = frame_stats["bmax"].get(r["frame"], 0) or 1
    return base_feats(r) + [cross, n_rows, n_src, cross / max(1, len(cells)), len(cells) / gt,
                            gt, kp, bp, bmax]


def pairwise_concordance(pred, true):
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
    print("候选", len(rows), "帧", len(frames))

    # 帧内分位与最大块字节（用本轮候选集自身，不引外部信息）
    fstats = {"k": {}, "bytes": {}, "bmax": {}}
    for f in frames:
        g = [r for r in rows if r["frame"] == f]
        ks = sorted({r["k"] for r in g})
        bs = sorted({r["bytes"] for r in g})
        fstats["k"][f] = {v: i / max(1, len(ks) - 1) for i, v in enumerate(ks)}
        fstats["bytes"][f] = {v: i / max(1, len(bs) - 1) for i, v in enumerate(bs)}
        fstats["bmax"][f] = max(r["bytes"] / max(1, r["k"]) for r in g)
    fs = {"k": {f: fstats["k"][f] for f in frames}, "bytes": {f: fstats["bytes"][f] for f in frames},
          "bmax": fstats["bmax"]}

    y = np.array([r["soft_f1"] for r in rows], float)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}

    uf = frames
    folds = [set(uf[i::5]) for i in range(5)]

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
        cs, rec = [], []
        for f in uf:
            m = ok & (fidx == f)
            if m.sum() < 2:
                continue
            c = pairwise_concordance(pred[m], y[m])
            if c is not None:
                cs.append(c)
            for L in LAYERS:
                mm = m & (layers == L)
                b = base.get((f, L))
                if b is None or mm.sum() < 2:
                    continue
                tl, pl = y[mm], pred[mm]
                best = float(tl.max()); pick = float(tl[int(np.argmax(pl))])
                if best - b > 1e-6:
                    rec.append((pick - b) / (best - b))
        res = {"n_feat": X.shape[1], "concordance_median": round(float(np.median(cs)), 3),
               "concordance_mean": round(float(np.mean(cs)), 3),
               "recovery_median": round(float(np.median(rec)), 3),
               "recovery_mean": round(float(np.mean(rec)), 3)}
        print(f"{name:<12} {res}")
        return res, pred

    Xb = np.array([base_feats(r) for r in rows], float)
    Xa = np.array([aug_feats(r, fs) for r in rows], float)
    rb, pb = run("base", Xb)
    ra, pa = run("aug", Xa)

    diff = []
    for f in frames:
        m = ~np.isnan(pa) & ~np.isnan(pb) & (fidx == f)
        if m.sum() < 2:
            continue
        def rec_of(p):
            out = []
            for L in LAYERS:
                mm = m & (layers == L)
                b = base.get((f, L))
                if b is None or mm.sum() < 2:
                    continue
                tl = y[mm]; best = float(tl.max()); pick = float(tl[int(np.argmax(p[mm]))])
                if best - b > 1e-6:
                    out.append((pick - b) / (best - b))
            return np.mean(out) if out else np.nan
        a, bb2 = rec_of(pa), rec_of(pb)
        if not np.isnan(a) and not np.isnan(bb2):
            diff.append(a - bb2)
    pos = float(np.mean([x > 0 for x in diff])) if diff else None
    print(f"逐帧恢复率配对差：均值 {np.mean(diff):+.3f}，提升帧占比 {pos}")
    out = {"base": rb, "aug": ra, "paired_diff_mean": round(float(np.mean(diff)), 3) if diff else None,
           "pairs_improved": round(pos, 3) if pos is not None else None,
           "verdict": ("aug_pass" if (ra["recovery_median"] >= 0.80 and ra["concordance_median"] >= 0.851)
                       else "aug_fail")}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("判定", out["verdict"], "→", OUT)


if __name__ == "__main__":
    main()

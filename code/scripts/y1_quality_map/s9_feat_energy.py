# -*- coding: utf-8 -*-
"""2.1.4 能量特征检验：main_m3.json（slots 含能量与块字节）上比 base / +energy / +energy+aug。

判据见 2.1.4 预注册：一致率≥0.856、增益≥0.0169 为过；命中率≥0.53 为强。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

PATH = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/main_m3.json")
OUT = PATH.replace(".json", "_energy.json")
LAYERS = ("20k", "60k", "120k", "inf")


def parse(r):
    s = r.get("slots") or []
    src = [x[0] for x in s]
    cells = {(x[1], x[2], x[3]) for x in s}
    es = [x[4] for x in s if len(x) > 4]
    bs = [x[5] for x in s if len(x) > 5]
    return s, src, cells, es, bs


def base_feats(r):
    s, src, cells, es, bs = parse(r)
    return [r["k"], r["bytes"], r["gt"], src.count("D"), src.count("R"), src.count("V"),
            len(cells), len(s) - len(cells), r["bytes"] / max(1, r["k"]),
            1 if r["layer"] == "inf" else 0, 1 if r["layer"] == "60k" else 0, 1 if r["layer"] == "120k" else 0]


def energy_feats(r, fs):
    s, src, cells, es, bs = parse(r)
    if not es:
        return [0.0] * 6
    e = np.array(es, float)
    b = np.array(bs, float) if bs else np.zeros_like(e)
    tot = float(e.sum()) or 1.0
    thr = fs["e_p90"].get(r["frame"], 0.0)
    return [float(e.sum()), float(e.mean()), float(e.max()), float(e.max() / tot),
            float(e.sum() / max(1.0, r["bytes"])), float(np.mean(e > thr))]


def aug_feats(r, fs):
    s, src, cells, es, bs = parse(r)
    cmap = {}
    for _, rr, bh, bw, *_ in s:
        cmap.setdefault((bh, bw), set()).add(rr)
    cross = sum(1 for v in cmap.values() if len(v) > 1)
    gt = max(1, r["gt"])
    ks = sorted(fs["k"][r["frame"]]); kp = fs["k"][r["frame"]].get(r["k"], 0.5)
    bp = fs["bytes"][r["frame"]].get(r["bytes"], 0.5)
    return [cross, len({x[1] for x in s}), len({x[0] for x in s}), cross / max(1, len(cmap)),
            len(cmap) / gt, kp, bp]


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
    fs = {"k": {}, "bytes": {}, "e_p90": {}}
    for f in frames:
        g = [r for r in rows if r["frame"] == f]
        ks = sorted({r["k"] for r in g}); bs = sorted({r["bytes"] for r in g})
        fs["k"][f] = {v: i / max(1, len(ks) - 1) for i, v in enumerate(ks)}
        fs["bytes"][f] = {v: i / max(1, len(bs) - 1) for i, v in enumerate(bs)}
        all_e = [x[4] for r in g for x in (r.get("slots") or []) if len(x) > 4]
        fs["e_p90"][f] = float(np.percentile(all_e, 90)) if all_e else 0.0

    y = np.array([r["soft_f1"] for r in rows], float)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    folds = [set(frames[i::5]) for i in range(5)]

    Xb = np.array([base_feats(r) for r in rows], float)
    Xe = np.array([base_feats(r) + energy_feats(r, fs) for r in rows], float)
    Xa = np.array([base_feats(r) + energy_feats(r, fs) + aug_feats(r, fs) for r in rows], float)

    def run(name, X):
        pred = np.full(len(y), np.nan)
        for te in folds:
            te_m = np.array([f in te for f in fidx]); tr = ~te_m
            g = GradientBoostingRegressor(max_depth=4, n_estimators=300, learning_rate=0.05,
                                          subsample=0.8, random_state=0)
            g.fit(X[tr], y[tr]); pred[te_m] = g.predict(X[te_m])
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
                mm = m & (layers == L); b = base.get((f, L))
                if b is None or mm.sum() < 2:
                    continue
                tl, pl = y[mm], pred[mm]
                ip, io = int(np.argmax(pl)), int(np.argmax(tl))
                hits.append(1.0 if ip == io else 0.0)
                gains.append(float(tl[ip]) - b); regs.append(float(tl[io]) - float(tl[ip]))
        res = {"n_feat": int(X.shape[1]), "concordance": round(float(np.median(cs)), 3),
               "hit_rate": round(float(np.mean(hits)), 3), "gain": round(float(np.mean(gains)), 4),
               "regret": round(float(np.mean(regs)), 4)}
        print(f"{name:<10} {res}")
        return res

    rb = run("base", Xb); re_ = run("base+E", Xe); ra = run("base+E+aug", Xa)
    ok1 = re_["concordance"] >= 0.856 and re_["gain"] >= 0.0169
    ok2 = re_["hit_rate"] >= 0.53
    verdict = "energy_key" if (ok1 and ok2) else ("energy_help" if ok1 else "energy_no_help")
    out = {"base": rb, "energy": re_, "energy_aug": ra, "criterion_main": ok1, "criterion_hit": ok2,
           "verdict": verdict}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("判定", verdict, "→", OUT)


if __name__ == "__main__":
    main()

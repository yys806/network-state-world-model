# -*- coding: utf-8 -*-
"""S9v2 复评：字节账修正后的数据上，重训集合网与 GBDT（连续帧块 5 折、无 GT 特征）。

判据见 2.2.2：主看可捕获比例；集合网相对 GBDT 优势 <2 点则判「选择器优势不成立」。
inf 层只作参照不进主表（其 8 类候选退化成同一集合）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor

PATH = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v2/m200v3_5layer.json")
OUT = PATH.replace(".json", "_eval.json")
FIN = ("20k", "40k", "60k", "120k")
SRC = {"V": 0, "R": 1, "D": 2}
NB = 256.0


def block_feats(rows, frames, kmax=128):
    scale = {}
    for f in frames:
        es = [x[4] for r in rows if r["frame"] == f for x in (r.get("slots") or []) if len(x) > 4]
        scale[f] = float(np.percentile(es, 95)) if es else 1.0
    X = np.zeros((len(rows), kmax, 8), np.float32)
    M = np.zeros((len(rows), kmax), np.float32)
    S = np.zeros((len(rows), 6), np.float32)
    for i, r in enumerate(rows):
        s = sorted((r.get("slots") or []), key=lambda z: -z[4])[:kmax]
        sc = max(1e-6, scale[r["frame"]])
        seen = set()
        for j, (src, rr, bh, bw, e, b) in enumerate(s):
            X[i, j, 0] = np.log1p(max(0.0, e) / sc * 100.0)
            X[i, j, 1] = np.log1p(max(0.0, b))
            X[i, j, 2 + SRC.get(src, 0)] = 1.0
            X[i, j, 5] = bh / NB
            X[i, j, 6] = bw / NB
            X[i, j, 7] = 1.0 if (rr, bh, bw) in seen else 0.0
            seen.add((rr, bh, bw))
            M[i, j] = 1.0
        k = max(1, len(s))
        es = [x[4] / sc for x in s] or [0.0]
        bs = [x[5] for x in s] or [0]
        uniq = len({(x[1], x[2], x[3]) for x in s}) or 1
        S[i] = [np.log1p(len(s)), np.log1p(sum(bs)), float(np.mean(es)), float(np.max(es)),
                1.0 - uniq / k, len({x[0] for x in s}) if s else 0]
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(S)


def gbdt_feats(r):
    s = r["slots"] or []
    if not s:
        return [0.0] * 19
    e = np.array([x[4] for x in s], float)
    b = np.array([x[5] for x in s], float)
    src = [x[0] for x in s]
    cells = {(x[1], x[2], x[3]) for x in s}
    k = len(s)
    return [np.log1p(k), np.log1p(b.sum()), float(np.mean(e)), float(np.max(e)), float(np.std(e)),
            float(np.percentile(e, 90)), float(b.mean()), float(np.log1p(b.max())),
            src.count("V") / k, src.count("R") / k, src.count("D") / k, len(cells) / k,
            float(np.mean([x[2] for x in s])), float(np.mean([x[3] for x in s])),
            float(np.std([x[2] for x in s])), float(np.std([x[3] for x in s])),
            1.0 if r["layer"] == "40k" else 0.0, 1.0 if r["layer"] == "60k" else 0.0, 1.0 if r["layer"] == "120k" else 0.0]


class SetNet(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.blk = nn.Sequential(nn.Linear(8, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.att = nn.Sequential(nn.Linear(h, 16), nn.Tanh(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(3 * h + 6, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m, s):
        z = self.blk(x)
        mm = m.unsqueeze(-1)
        mean = (z * mm).sum(1) / mm.sum(1).clamp(min=1.0)
        mx = z.masked_fill(mm == 0, -1e9).max(1).values
        mx = torch.where(torch.isfinite(mx.to(torch.float32)), mx, torch.zeros_like(mx))
        a = self.att(z).masked_fill(mm == 0, -1e9)
        w = torch.softmax(a, dim=1)
        return self.head(torch.cat([mean, mx, (z * w).sum(1), s], 1)).squeeze(-1)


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


def metrics(pred, y, fidx, layers, base, frames):
    cs, hits, gains, regs = [], [], [], []
    per_layer = {L: [[], [], []] for L in FIN}
    for f in frames:
        m = (~np.isnan(pred)) & (fidx == f)
        if m.sum() < 2:
            continue
        c = conc(pred[m], y[m])
        if c is not None:
            cs.append(c)
        for L in FIN:
            mm = m & (layers == L)
            b = base.get((f, L))
            if b is None or mm.sum() < 2:
                continue
            tl, pl = y[mm], pred[mm]
            ip, io = int(np.argmax(pl)), int(np.argmax(tl))
            g = float(tl[ip]) - b
            r = float(tl[io]) - float(tl[ip])
            hits.append(1.0 if ip == io else 0.0)
            gains.append(g); regs.append(r)
            per_layer[L][0].append(g); per_layer[L][1].append(r)
            per_layer[L][2].append(1.0 if ip == io else 0.0)
    gain, regret = float(np.mean(gains)), float(np.mean(regs))
    out = {"concordance": round(float(np.median(cs)), 3), "hit_rate": round(float(np.mean(hits)), 3),
           "gain": round(gain, 4), "regret": round(regret, 4),
           "capture": round(gain / (gain + regret), 3) if gain + regret > 0 else None,
           "per_layer": {L: {"gain": round(float(np.mean(v[0])), 4), "regret": round(float(np.mean(v[1])), 4),
                             "hit": round(float(np.mean(v[2])), 3)} for L, v in per_layer.items() if v[0]}}
    return out


def main():
    d = json.load(open(PATH, encoding="utf-8"))
    rows0 = d["rows"]
    bad = [r for r in rows0 if not r.get("valid", True)]
    rows = [r for r in rows0 if r.get("valid", True) and r["layer"] in FIN and "soft_f1" in r]
    frames = sorted({r["frame"] for r in rows})
    print(f"总行 {len(rows0)}｜作废 {len(bad)}｜入模 {len(rows)}｜帧 {len(frames)}")
    y = np.array([r["soft_f1"] for r in rows], np.float32)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    X, M, S = block_feats(rows, frames)
    G = np.array([gbdt_feats(r) for r in rows], float)

    n = len(frames); step = n // 5
    folds = [set(frames[k * step:(k + 1) * step]) for k in range(5)]

    # 集合网
    torch.manual_seed(0)
    pred_sn = np.full(len(rows), np.nan)
    for te in folds:
        te_m = np.array([f in te for f in fidx]); tr = ~te_m
        if tr.sum() < 100:
            continue
        net = SetNet(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xt, Mt, St = X[torch.from_numpy(tr)], M[torch.from_numpy(tr)], S[torch.from_numpy(tr)]
        yt = torch.from_numpy(y[tr]); ftr = fidx[tr]
        pairs = []
        for f in sorted(set(ftr.tolist())):
            idx = np.where(ftr == f)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    pairs.append((idx[a], idx[b]))
        pairs = np.array(pairs, np.int64)
        for ep in range(80):
            net.train(); opt.zero_grad()
            out = net(Xt, Mt, St)
            pi, pj = torch.from_numpy(pairs[:, 0]), torch.from_numpy(pairs[:, 1])
            g = yt[pi] - yt[pj]
            keep = g.abs() > 1e-6
            loss = torch.zeros(())
            if keep.sum() > 0:
                d2 = out[pi[keep]] - out[pj[keep]]
                loss = loss + torch.clamp(0.02 - torch.sign(g[keep]) * d2, min=0).mean()
            loss = loss + 0.1 * ((out - yt) ** 2).mean()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred_sn[te_m] = net(X[torch.from_numpy(te_m)], M[torch.from_numpy(te_m)], S[torch.from_numpy(te_m)]).numpy()

    # GBDT（无 GT 特征）
    pred_gb = np.full(len(rows), np.nan)
    for te in folds:
        te_m = np.array([f in te for f in fidx])
        g = GradientBoostingRegressor(max_depth=4, n_estimators=300, learning_rate=0.05,
                                      subsample=0.8, random_state=0)
        g.fit(G[~te_m], y[~te_m])
        pred_gb[te_m] = g.predict(G[te_m])

    np.savez(OUT.replace(".json", "_pred.npz"), pred_sn=pred_sn, pred_gb=pred_gb,
             y=y, frame=fidx, layer=layers)
    res = {"rows": len(rows), "dropped_invalid": len(bad),
           "setnet": metrics(pred_sn, y, fidx, layers, base, frames),
           "gbdt": metrics(pred_gb, y, fidx, layers, base, frames)}
    cp_sn = res["setnet"]["capture"]; cp_gb = res["gbdt"]["capture"]
    res["verdict"] = ("setnet_wins" if cp_sn and cp_gb and cp_sn - cp_gb >= 0.02 else "no_advantage")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT)


if __name__ == "__main__":
    main()

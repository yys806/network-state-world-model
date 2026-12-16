#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""同一 blocked 切分下，SetNet（7维块+2维帧级）vs MLP（19维含覆盖）对照。

目的：解释「2.7.6 的 SetNet 给 0.0887，而本轮 MLP 给 0.1957」到底是
      (a) 模型差异，还是 (b) 2.7.7 的 0.0723 来自按帧随机切分的邻帧泄漏。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, load, pad  # noqa: E402
from y1_pool_audit import MLP, build, pool_stats  # noqa: E402
from y1_stratified_audit import blocked_folds  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_model_compare.json"
SEEDS = (0, 1, 2)


def run_setnet(rows, folds):
    X, M, E, Y = pad(rows)
    fr = np.array([r["frame"] for r in rows])
    per_seed = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
            emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
            torch.manual_seed(seed * 100 + k)
            net = SetNet()
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt = torch.from_numpy((X[tr] - mu) / sd); mt = torch.from_numpy(M[tr])
            et = torch.from_numpy((E[tr] - emu) / esd); yt = torch.from_numpy(Y[tr])
            n = int(tr.sum())
            for _ in range(220):
                net.train()
                perm = torch.randperm(n)
                for i in range(0, n, 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(net(xt[j], mt[j], et[j]), yt[j]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                oof[te] = net(torch.from_numpy((X[te] - mu) / sd),
                              torch.from_numpy(M[te]),
                              torch.from_numpy((E[te] - emu) / esd)).numpy()
        per_seed.append(oof)
    return per_seed, Y


def run_mlp(rows, folds, pool):
    X, Y = build(rows, pool)
    fr = np.array([r["frame"] for r in rows])
    per_seed = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            torch.manual_seed(seed * 100 + k)
            m = MLP(X.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt, yt = torch.from_numpy((X[tr] - mu) / sd), torch.from_numpy(Y[tr])
            n = int(tr.sum())
            for _ in range(220):
                m.train()
                perm = torch.randperm(n)
                for i in range(0, n, 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(m(xt[j]), yt[j]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                oof[te] = m(torch.from_numpy((X[te] - mu) / sd)).numpy()
        per_seed.append(oof)
    return per_seed, Y


def report(name, preds, Y, rows):
    from scipy.stats import spearmanr
    fr = np.array([r["frame"] for r in rows])
    ok = np.isfinite(preds[0])
    p0 = preds[0][ok]; y = Y[ok]; f = fr[ok]
    within = [float(spearmanr(p0[f == x], y[f == x]).statistic)
              for x in np.unique(f) if np.ptp(p0[f == x]) > 0 and np.ptp(y[f == x]) > 0]
    maes = [float(np.abs(p[ok] - Y[ok]).mean()) for p in preds]
    cross = [float(spearmanr(p[ok], Y[ok]).statistic) for p in preds]
    return {"model": name, "n": int(ok.sum()),
            "mae": round(float(np.mean(maes)), 4),
            "mae_std": round(float(np.std(maes)), 4),
            "frame_spearman": round(float(np.median(within)), 4),
            "cross_frame_spearman": round(float(np.mean(cross)), 4)}


def main() -> int:
    torch.set_num_threads(2)
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    pool = pool_stats(rows)
    print(f"{len(rows)} 条 / {len(set(fr.tolist()))} 帧 / {len(folds)} 块（隔离带 5 帧）")

    p1, Y = run_setnet(rows, folds)
    r1 = report("SetNet(7维块+2维帧级)", p1, Y, rows)
    print(r1, flush=True)
    p2, _ = run_mlp(rows, folds, pool)
    r2 = report("MLP(19维含覆盖)", p2, Y, rows)
    print(r2, flush=True)

    out = {"n": len(rows), "n_frames": len(set(fr.tolist())),
           "split": "blocked CV, 5 连续帧块, 隔离带 5 帧", "seeds": list(SEEDS),
           "results": [r1, r2],
           "ref": {"2.7.6_SetNet_blocked": 0.0887, "2.7.7_MLP_按帧随机": 0.0723}}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

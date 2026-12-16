#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照：同一 fold、同一特征、同一 R1 口径下，y1_setnet.SetNet 与 y1_y111_four.SetNetD 的结果。

目的：查清「2.8.4 的 R1 = −0.0585」与「2.8.5 基线 R1 = 0.4287」为何打架。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import y1_setnet as S  # noqa: E402
from y1_setnet import load, pad as pad_old  # noqa: E402
from y1_stratified_audit import blocked_folds  # noqa: E402
from y1_y111_four import SetNetD, blocks_v1, pad as pad_new  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_class_compare.json"
SEEDS = (0,)


def r1_score(rows, pred, Y):
    from scipy.stats import spearmanr
    fr = np.array([r["frame"] for r in rows])
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rows])
    vals = []
    for f in np.unique(fr):
        for g in np.unique(fam[fr == f]):
            sel = (fr == f) & (fam == g)
            if sel.sum() < 5:
                continue
            if np.ptp(pred[sel]) == 0 or np.ptp(Y[sel]) == 0:
                continue
            vals.append(float(spearmanr(pred[sel], Y[sel]).statistic))
    return round(float(np.median(vals)), 4) if vals else None, len(vals)


def run(cls_kind):
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    if cls_kind == "old":
        X, M, E, Y = pad_old(rows)
    else:
        X, M, E, Y = pad_new(rows, blocks_v1)
    preds = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
            sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
            emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
            Etr = (E[tr] - emu) / esd; Ete = (E[te] - emu) / esd
            torch.manual_seed(seed * 100 + k)
            net = S.SetNet() if cls_kind == "old" else SetNetD(X.shape[-1])
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt = torch.from_numpy(Xtr); mt = torch.from_numpy(M[tr])
            et = torch.from_numpy(Etr); yt = torch.from_numpy(Y[tr])
            n = int(tr.sum())
            for _ in range(220):
                net.train()
                perm = torch.randperm(n)
                for i in range(0, n, 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(net(xt[j], mt[j], et[j]), yt[j]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                oof[te] = net(torch.from_numpy(Xte), torch.from_numpy(M[te]),
                              torch.from_numpy(Ete)).numpy()
        preds.append(oof)
    ok = np.isfinite(preds[0])
    r1, ng = r1_score([r for r, o in zip(rows, ok) if o], preds[0][ok], Y[ok])
    mae = round(float(np.abs(preds[0][ok] - Y[ok]).mean()), 4)
    return {"class": cls_kind, "R1": r1, "n_groups": ng, "mae": mae,
            "pred_mean": round(float(preds[0][ok].mean()), 4),
            "pred_std": round(float(preds[0][ok].std()), 4)}


def main() -> int:
    torch.set_num_threads(2)
    out = [run("old"), run("new")]
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for r in out:
        print(r, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

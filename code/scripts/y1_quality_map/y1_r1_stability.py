#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R1（同帧同族内相关）的稳定性：5 个种子 × 基线配置，报分布与自助区间。

为什么必须做：2.8.4 用旧类得 R1 −0.0585（3 种子均值），2.8.5 基线用新类得 0.4287（单种子），
同一 fold/特征/口径下两个模型类给出 −0.19 到 +0.43 —— 说明 R1 方差极大，
在拿到区间之前不能判「族内判断力有没有」。只算准确度（C49）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import load  # noqa: E402
from y1_stratified_audit import blocked_folds  # noqa: E402
from y1_y111_four import SetNetD, blocks_v1, pad  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_r1_stability.json"
SEEDS = (0, 1, 2, 3, 4)


def main() -> int:
    torch.set_num_threads(2)
    from scipy.stats import spearmanr
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    X, M, E, Y = pad(rows, blocks_v1)
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rows])

    per_seed = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
            sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
            emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
            torch.manual_seed(seed * 100 + k)
            net = SetNetD(X.shape[-1])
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
        ok = np.isfinite(oof)
        p = oof[ok]; y = Y[ok]; f = fr[ok]; fm = fam[ok]
        # 每个 (帧,族) 组一个相关值，全部保留供 bootstrap
        vals = []
        for x in np.unique(f):
            for g in np.unique(fm[f == x]):
                sel = (f == x) & (fm == g)
                if sel.sum() < 5:
                    continue
                if np.ptp(p[sel]) == 0 or np.ptp(y[sel]) == 0:
                    continue
                vals.append(float(spearmanr(p[sel], y[sel]).statistic))
        # 同帧内（整体）
        wf = []
        for x in np.unique(f):
            sel = f == x
            if sel.sum() >= 5 and np.ptp(p[sel]) > 0 and np.ptp(y[sel]) > 0:
                wf.append(float(spearmanr(p[sel], y[sel]).statistic))
        rec = {"seed": seed, "R1_median": round(float(np.median(vals)), 4),
               "R1_mean": round(float(np.mean(vals)), 4),
               "R1_std": round(float(np.std(vals)), 4),
               "n_groups": len(vals),
               "R2_median": round(float(np.median(wf)), 4) if wf else None,
               "mae": round(float(np.abs(p - y).mean()), 4),
               "_vals": vals}
        per_seed.append(rec)
        print({k: v for k, v in rec.items() if k != "_vals"}, flush=True)

    allv = np.array([v for r in per_seed for v in r["_vals"]])
    rng = np.random.default_rng(0)
    boots = [float(np.median(rng.choice(allv, len(allv), replace=True))) for _ in range(2000)]
    boots.sort()
    seeds_r1 = [r["R1_median"] for r in per_seed]
    out = {
        "per_seed": [{k: v for k, v in r.items() if k != "_vals"} for r in per_seed],
        "seed_R1": {"values": seeds_r1,
                    "mean": round(float(np.mean(seeds_r1)), 4),
                    "std": round(float(np.std(seeds_r1)), 4),
                    "min": round(float(np.min(seeds_r1)), 4),
                    "max": round(float(np.max(seeds_r1)), 4)},
        "pooled_group_bootstrap_median_ci95": [round(boots[50], 4), round(boots[1950], 4)],
        "note": "R1 按 (帧,族) 组算 Spearman 取中位；池化 2000 次自助给区间",
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决定性诊断：U 的帧内相关，是"真学到了块集好坏"，还是只学到"这是哪一类采样族"？

做法：把预测和真值各自减去**同帧同族**的均值，再算帧内相关。
  - 若去族均值后相关掉到接近 0 → 它只认得"采样族身份"，没学到块集质量；
  - 若仍保持较高 → 是真的在评块集。

只算准确度（C49）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, load, pad  # noqa: E402
from y1_stratified_audit import blocked_folds  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_family_confound.json"
SEEDS = (0, 1, 2)


def main() -> int:
    torch.set_num_threads(2)
    from scipy.stats import spearmanr
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    X, M, E, Y = pad(rows)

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

    ok = np.isfinite(per_seed[0])
    rr = [r for r, o in zip(rows, ok) if o]
    yy = Y[ok]; ff = fr[ok]
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rr])

    def within_spearman(p, y, group_keys):
        """按 group_keys 分组，算组内 Spearman，返回中位与均值。"""
        groups = defaultdict(list)
        for i, g in enumerate(group_keys):
            groups[g].append(i)
        vals = []
        for g, idx in groups.items():
            if len(idx) < 5:
                continue
            pv = p[idx]; yv = y[idx]
            if np.ptp(pv) == 0 or np.ptp(yv) == 0:
                continue
            vals.append(float(spearmanr(pv, yv).statistic))
        if not vals:
            return None, None, 0
        return round(float(np.median(vals)), 4), round(float(np.mean(vals)), 4), len(vals)

    res = {}
    for si, p in enumerate(per_seed):
        pp = p[ok]
        # ① 原样：同帧内相关
        m1, a1, n1 = within_spearman(pp, yy, ff)
        # ② 同帧同族内相关（只看族内部能不能分）
        keys2 = [f"{f}|{g}" for f, g in zip(ff, fam)]
        m2, a2, n2 = within_spearman(pp, yy, keys2)
        # ③ 减掉同帧同族均值后再算同帧内相关
        p_adj = pp.copy(); y_adj = yy.copy()
        groups = defaultdict(list)
        for i, k in enumerate(keys2):
            groups[k].append(i)
        for k, idx in groups.items():
            if len(idx) < 2:
                continue
            p_adj[idx] = pp[idx] - pp[idx].mean()
            y_adj[idx] = yy[idx] - yy[idx].mean()
        m3, a3, n3 = within_spearman(p_adj, y_adj, ff)
        res[si] = {"same_frame": m1, "same_frame_same_family": m2,
                   "after_removing_family_mean": m3, "n_groups": (n1, n2, n3)}
        print(f"seed {si}: 同帧 {m1} | 同帧同族 {m2} | 去族均值后 {m3}", flush=True)

    def agg(key, i):
        v = [res[s][key] for s in res if res[s][key] is not None]
        return round(float(np.mean(v)), 4) if v else None

    out = {"per_seed": {str(k): v for k, v in res.items()},
           "summary": {k: agg(k, i) for i, k in enumerate(
               ("same_frame", "same_frame_same_family", "after_removing_family_mean"))},
           "note": "同帧相关是整体；同帧同族是族内排序；去族均值后=剔除族身份后还剩多少"}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐族诊断：在"同帧同族"内，模型到底能不能分好坏（按族分开报，只报真值有方差的族）。

解决 y1_family_confound 里 0.7203 / -0.0585 / 0.6089 三个数互相打架的问题：
  - 若某族真值方差极小（如 rand/uniform/spatial），族内 Spearman 是噪声，会把中位数拖到 0；
  - 所以按族分开报，并标出该族真值标准差。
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
OUT = P / "results/s9v4/u_per_family.json"
SEEDS = (0, 1, 2)


def main() -> int:
    torch.set_num_threads(2)
    from scipy.stats import spearmanr
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    X, M, E, Y = pad(rows)

    oofs = []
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
        oofs.append(oof)

    ok = np.isfinite(oofs[0])
    rr = [r for r, o in zip(rows, ok) if o]
    yy = Y[ok]; ff = fr[ok]
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rr])
    preds = [p[ok] for p in oofs]

    out = {}
    for f_name in sorted(set(fam.tolist())):
        m = fam == f_name
        yv = yy[m]
        rec = {"n": int(m.sum()), "truth_mean": round(float(yv.mean()), 4),
               "truth_std": round(float(yv.std()), 4)}
        # 帧内、族内 Spearman（每帧算一次，再取中位）
        vals = []
        for f in np.unique(ff[m]):
            sel = m & (ff == f)
            if sel.sum() < 5:
                continue
            pv = preds[0][sel]; yvv = yy[sel]
            if np.ptp(pv) == 0 or np.ptp(yvv) == 0:
                continue
            vals.append(float(spearmanr(pv, yvv).statistic))
        rec["within_frame_within_family_spearman_median"] = round(float(np.median(vals)), 4) if vals else None
        rec["n_frame_groups"] = len(vals)
        # 族内池化相关（跨帧，含帧难度）
        if np.ptp(preds[0][m]) > 0 and np.ptp(yv) > 0:
            rec["pooled_within_family_spearman"] = round(float(spearmanr(preds[0][m], yv).statistic), 4)
        # 族内 MAE
        rec["mae"] = round(float(np.mean([float(np.abs(p[m] - yv).mean()) for p in preds])), 4)
        out[f_name] = rec

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{'族':<16}{'n':>5}{'真值σ':>8}{'帧内族内ρ':>11}{'池化ρ':>8}{'MAE':>8}")
    for k, v in out.items():
        print(f"{k:<16}{v['n']:>5}{v['truth_std']:>8.3f}"
              f"{str(v['within_frame_within_family_spearman_median']):>11}"
              f"{str(v.get('pooled_within_family_spearman')):>8}{v['mae']:>8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

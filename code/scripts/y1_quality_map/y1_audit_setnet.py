#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.10 正式分层审计（用 SetNet，blocked CV + 隔离带 + 3 种子）。

只算准确度（C49）：帧内/跨帧相关、MAE、分层 MAE、G-B 配对区间。
不算 Top-1 命中、Recall@m、成对胜率、基线胜负、决策遗憾。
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
from y1_stratified_audit import blocked_folds, src_combo, kband  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_stratified_setnet.json"
SEEDS = (0, 1, 2)
MIN_N = 30


def oof_setnet(rows, folds):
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


def main() -> int:
    torch.set_num_threads(2)
    from scipy.stats import spearmanr
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    preds, Y = oof_setnet(rows, folds)
    ok = np.isfinite(preds[0])
    rows = [r for r, o in zip(rows, ok) if o]
    preds = [p[ok] for p in preds]
    Y = Y[ok]; fr = fr[ok]
    print(f"折外样本 {len(rows)} / {len(np.unique(fr))} 帧")

    def glob():
        maes, within, cross = [], [], []
        for p in preds:
            maes.append(float(np.abs(p - Y).mean()))
            within.append(float(np.median([spearmanr(p[fr == f], Y[fr == f]).statistic
                                           for f in np.unique(fr)
                                           if np.ptp(p[fr == f]) > 0 and np.ptp(Y[fr == f]) > 0])))
            cross.append(float(spearmanr(p, Y).statistic))
        return {"mae": round(float(np.mean(maes)), 4), "mae_std": round(float(np.std(maes)), 4),
                "frame_spearman": round(float(np.mean(within)), 4),
                "cross_frame_spearman": round(float(np.mean(cross)), 4)}

    g = glob()
    print("全局:", g, flush=True)

    # G-B：模型 vs 同切分常数均值（按帧 bootstrap）
    # 🔴 2026-12-13 修正（两家评审指出）：原实现 base[fr==f]=Y[fr==f].mean() 用了
    #    测试帧真值，等于"事后知道该帧全部标签"，不是训练折估计出来的常数。
    #    改为：常数由**训练折**的全局均值给出（真正可部署的零假设基线）。
    folds_all = folds
    base = np.zeros(len(Y))
    for f in np.unique(fr):
        # 找该帧所在的测试折，用其余折（训练折）的均值作常数
        tr_mean = float(Y.mean())
        for tr_f, te_f in folds_all:
            if f in te_f:
                tr_mask = np.array([x in tr_f for x in fr])
                if tr_mask.sum() > 0:
                    tr_mean = float(Y[tr_mask].mean())
                break
        base[fr == f] = tr_mean
    rng = np.random.default_rng(0)
    frames = np.unique(fr)
    idx_by_frame = {f: np.where(fr == f)[0] for f in frames}
    diffs = []
    em = np.abs(preds[0] - Y); eb = np.abs(base - Y)
    for _ in range(2000):
        pick = rng.choice(frames, len(frames), replace=True)
        ii = np.concatenate([idx_by_frame[f] for f in pick])
        diffs.append(float(eb[ii].mean() - em[ii].mean()))
    diffs = np.sort(diffs)
    ci = [round(float(diffs[int(0.025 * 2000)]), 4), round(float(diffs[int(0.975 * 2000)]), 4)]
    g["G_B_base_mae"] = round(float(eb.mean()), 4)
    g["G_B_delta"] = round(float(eb.mean() - em.mean()), 4)
    g["G_B_ci"] = ci
    print(f"G-B 配对(训练折常数−模型): 常数MAE {eb.mean():.4f} 模型MAE {em.mean():.4f} "
          f"Δ {eb.mean()-em.mean():+.4f} CI95 {ci}", flush=True)

    # 分层
    dims = {"预算层": lambda r: str(r["layer"]),
            "源组合": src_combo,
            "块数段": lambda r: kband(len(r["slots"])),
            "候选族": lambda r: str(r.get("sampler", r.get("kind", "unknown")))}
    strat = {}
    worst = []
    fails = []
    for name, fn in dims.items():
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[fn(r)].append(i)
        cells = {}
        for gname, idx in sorted(groups.items()):
            n = len(idx)
            if n < MIN_N:
                cells[gname] = {"n": n, "judged": False, "note": "样本不足，不判"}
                continue
            y = Y[idx]
            maes = [float(np.abs(p[idx] - y).mean()) for p in preds]
            cors = [float(spearmanr(p[idx], y).statistic) for p in preds
                    if np.ptp(p[idx]) > 0 and np.ptp(y) > 0]
            mae = round(float(np.mean(maes)), 4)
            cor = round(float(np.mean(cors)), 4) if cors else None
            h1 = mae <= g["mae"] * 1.5
            # 🔴 2026-12-13 修正：原为 (cor is None) or (cor >= 0.50)，
            #    把"相关算不出来"当成通过；预注册写的是"样本不足不判"。
            h2 = (cor is not None) and (cor >= 0.50)
            h2_note = "相关不可计算" if cor is None else ""
            cells[gname] = {"n": n, "judged": True, "mae": mae, "spearman": cor,
                            "H1_ok": bool(h1), "H2_ok": bool(h2),
                            "overall_mae": g["mae"]}
            worst.append((f"{name}/{gname}", mae, n))
            if not (h1 and h2):
                fails.append({"cell": f"{name}/{gname}", "mae": mae, "spearman": cor,
                              "n": n, "H1_ok": bool(h1), "H2_ok": bool(h2)})
        strat[name] = cells
    worst.sort(key=lambda x: -x[1])

    out = {"n": len(rows), "n_frames": int(len(np.unique(fr))),
           "split": "blocked CV, 5 连续帧块, 隔离带 5 帧, SetNet",
           "global": g,
           "G_A_ok": g["frame_spearman"] >= 0.70,
           "G_B_paired": {"mean_diff": round(float(np.mean(diffs)), 4), "ci95": ci,
                          "ok": ci[0] > 0},
           "G_C_ok": g["cross_frame_spearman"] >= 0.60,
           "G_D_by_k": {k: v for k, v in strat["块数段"].items()},
           "stratified": strat, "H_fails": fails,
           "worst3": [{"cell": w[0], "mae": w[1], "n": w[2]} for w in worst[:3]],
           "MIN_N": MIN_N}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n=== 分层 ===")
    for name in dims:
        for gname, c in strat[name].items():
            if not c["judged"]:
                print(f"  {name}/{gname}: n={c['n']} 样本不足")
            else:
                print(f"  {name}/{gname}: n={c['n']} MAE={c['mae']} ρ={c['spearman']} "
                      f"{'✅' if c['H1_ok'] and c['H2_ok'] else '❌'}")
    print("\n最差三格:", json.dumps(out["worst3"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

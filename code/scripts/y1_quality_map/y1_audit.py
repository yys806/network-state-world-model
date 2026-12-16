#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.5 估价器审计：按两家评审意见重做验收（0 元，本机 CPU）。

修的三件事：
 ① **blocked CV**：按连续帧块切，折间留 5 帧隔离带（原按帧随机切会把邻帧放进训练）；
 ② **同预算 Top-1 遗憾**：只在同一 (帧, 预算层) 组内比，避免"预算大分就高"撑起 Spearman；
 ③ **多种子**：3 个种子报均值±标准差（原来单种子）。

另把"只有固定规则的 88 帧"与"含扰动族的 12 帧"分开报，看指标到底由谁撑起来。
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

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_audit_blocked.json"
SEEDS = (0, 1, 2)
EMBARGO = 5
NBLOCK = 5


def blocked_folds(frames, n_block=NBLOCK, embargo=EMBARGO):
    """把连续帧按区间切成 n_block 块；每块做测试时，训练集去掉该块±embargo。"""
    fs = sorted(frames)
    size = int(np.ceil(len(fs) / n_block))
    out = []
    for b in range(n_block):
        blk = set(fs[b * size:(b + 1) * size])
        if not blk:
            continue
        lo, hi = min(blk), max(blk)
        test = np.array([f in blk for f in fs])
        train_frames = [f for f in fs if f < lo - embargo or f > hi + embargo]
        out.append((set(train_frames), blk))
    return out


def metrics(rows, pred, frames_arr, layer_arr):
    from scipy.stats import spearmanr
    y = np.array([r["soft_f1"] for r in rows], float)
    err = np.abs(pred - y)

    # 帧内相关（全部组）
    within = []
    for f in np.unique(frames_arr):
        m = frames_arr == f
        if np.ptp(pred[m]) > 0 and np.ptp(y[m]) > 0:
            within.append(float(spearmanr(pred[m], y[m]).statistic))

    # 同预算 Top-1 遗憾：只在 (帧, 层) 组内，且组内至少 2 个候选
    regrets, hits = [], []
    for f in np.unique(frames_arr):
        for lay in np.unique(layer_arr):
            m = (frames_arr == f) & (layer_arr == lay)
            if m.sum() < 2 or np.ptp(y[m]) == 0:
                continue
            best = float(y[m].max())
            picked = float(y[m][int(np.argmax(pred[m]))])
            regrets.append(best - picked)
            hits.append(1.0 if picked >= best - 1e-9 else 0.0)

    cross = float(spearmanr(pred, y).statistic) if len(within) > 1 else float("nan")
    return {
        "n": int(len(y)),
        "GA_frame_spearman_median": round(float(np.median(within)), 4) if within else None,
        "GB_mae": round(float(err.mean()), 4),
        "GC_cross_frame_spearman": round(float(cross), 4),
        "same_budget_top1_regret_mean": round(float(np.mean(regrets)), 4) if regrets else None,
        "same_budget_top1_hit_rate": round(float(np.mean(hits)), 4) if hits else None,
        "same_budget_n_groups": len(regrets),
    }


def main() -> int:
    torch.set_num_threads(2)
    rows = load()
    X, M, E, Y = pad(rows)
    n_max = X.shape[1]
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    emu, esd = E.mean(0), E.std(0) + 1e-6
    Xn, En = (X - mu) / sd, (E - emu) / esd
    fr = np.array([r["frame"] for r in rows])
    lay = np.array([str(r["layer"]) for r in rows])
    # 帧段标记：含扰动族（sampler 非规则）的帧
    # 只有"新标签表里带富候选族"的帧才算扰动帧；旧表的 kind 是 greedy/near/cross/nodup/rand/swap1/swap2/smallk
    PERTURB_SAMPLERS = {"perturb_drop", "perturb_swap", "perturb_add",
                        "resource_mix", "spatial", "uniform", "greedy_anchor"}
    perturb_frames = {int(r["frame"]) for r in rows
                      if str(r.get("sampler", "")) in PERTURB_SAMPLERS}
    frames = sorted(set(fr.tolist()))
    folds = blocked_folds(frames)
    print(f"样本 {len(rows)} / 帧 {len(frames)} / 隔离带 {EMBARGO} 帧 / 块数 {len(folds)}")

    per_seed = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr])
            te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            torch.manual_seed(seed * 100 + k)
            net = SetNet()
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt, mt, et, yt = map(torch.from_numpy, (Xn[tr], M[tr], En[tr], Y[tr]))
            for _ in range(220):
                net.train()
                perm = torch.randperm(int(tr.sum()))
                for i in range(0, int(tr.sum()), 64):
                    idx = perm[i:i + 64]
                    opt.zero_grad()
                    lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                oof[te] = net(torch.from_numpy(Xn[te]), torch.from_numpy(M[te]),
                              torch.from_numpy(En[te])).numpy()
        ok = np.isfinite(oof)
        sub = [r for r, o in zip(rows, ok) if o]
        m_all = metrics(sub, oof[ok], fr[ok], lay[ok])
        mp = np.array([int(f) in perturb_frames for f in fr[ok]])
        m_pert = metrics([r for r, p in zip(sub, mp) if p], oof[ok][mp], fr[ok][mp], lay[ok][mp]) if mp.sum() > 30 else None
        per_seed.append({"seed": seed, "all": m_all, "perturb_frames_only": m_pert})
        print(f"  seed {seed}: 全部 {m_all['GA_frame_spearman_median']} / 扰动帧 "
              f"{m_pert['GA_frame_spearman_median'] if m_pert else None}", flush=True)

    def agg(key, sub=None):
        vals = [s["all"][key] for s in per_seed if s["all"][key] is not None]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                "n_seed": len(vals)}

    summary = {k: agg(k) for k in ("GA_frame_spearman_median", "GB_mae",
                                   "GC_cross_frame_spearman",
                                   "same_budget_top1_regret_mean",
                                   "same_budget_top1_hit_rate")}
    out = {"n_rows": len(rows), "n_frames": len(frames), "n_max_feature_denom": int(n_max),
           "seeds": list(SEEDS), "embargo_frames": EMBARGO, "n_blocks": len(folds),
           "perturb_frames": sorted(perturb_frames),
           "summary_all": summary, "per_seed": per_seed,
           "note": "换成了按连续帧块切 + 5 帧隔离带；另报同预算 Top-1 遗憾，避免预算层撑起 Spearman"}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

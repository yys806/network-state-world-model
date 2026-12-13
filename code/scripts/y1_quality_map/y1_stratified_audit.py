#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.10 分层准确度审计（0 元，本机 CPU）。

只算准确度：帧内/跨帧相关、MAE、分层 MAE。
**不算** Top-1 命中、Recall@m、成对胜率、任何基线胜负、决策遗憾（C49）。

判据：G-A~G-D 全局四条 + H-1/H-2 分层（每格 MAE ≤ 整体×1.5、相关 ≥0.50，n≥30 才判）。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import load  # noqa: E402
from y1_pool_audit import MLP, build, pool_stats  # noqa: E402
from y1_s8b_eval import load_s8  # noqa: E402

P = Path(r"D:/hermes-yan/projects/PIJWM")
OUT = P / "results/s9v4/u_stratified_audit.json"
SEEDS = (0, 1, 2)
EMBARGO = 5
NBLOCK = 5
MIN_N = 30
BUDGETS = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}


def src_combo(r):
    srcs = sorted({str(s[0]) for s in r["slots"]})
    m = {"D": "无人机", "R": "路侧", "V": "车"}
    return "+".join(m.get(x, x) for x in srcs)


def kband(k):
    if k <= 4:
        return "k≤4"
    if k <= 9:
        return "5–9"
    if k <= 19:
        return "10–19"
    return "k≥20"


def blocked_folds(frames, n_block=NBLOCK, embargo=EMBARGO):
    fs = sorted(frames)
    size = int(np.ceil(len(fs) / n_block))
    out = []
    for b in range(n_block):
        blk = set(fs[b * size:(b + 1) * size])
        if not blk:
            continue
        lo, hi = min(blk), max(blk)
        out.append((set(f for f in fs if f < lo - embargo or f > hi + embargo), blk))
    return out


def oof_predict(a_rows, b_rows=None, use_b=False):
    """场景 A 内部 blocked CV（可选用 B 训练、B 留出评测）。"""
    # 池按场景各自算：A(140–239) 与 S8(0–312) 帧号会相撞，合算会把同号帧并池
    pool_a = pool_stats(a_rows)
    pool_b = pool_stats(b_rows or [])
    Xa, Ya = build(a_rows, pool_a)
    if not use_b:
        fr = np.array([r["frame"] for r in a_rows])
        folds = blocked_folds(sorted(set(fr.tolist())))
        per_seed = []
        for seed in SEEDS:
            oof = np.full(len(Ya), np.nan)
            for k, (tr_f, te_f) in enumerate(folds):
                tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6
                torch.manual_seed(seed * 100 + k)
                m = MLP(Xa.shape[1])
                opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
                lossf = torch.nn.MSELoss()
                xt, yt = torch.from_numpy((Xa[tr] - mu) / sd), torch.from_numpy(Ya[tr])
                n = int(tr.sum())
                for _ in range(400):
                    m.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 64):
                        j = perm[i:i + 64]
                        opt.zero_grad(); lossf(m(xt[j]), yt[j]).backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    oof[te] = m(torch.from_numpy((Xa[te] - mu) / sd)).numpy()
            per_seed.append(oof)
        return a_rows, per_seed

    # 双场景：A 全量 + B 训练块 → B 留出块
    Xb, Yb = build(b_rows, pool_b)
    fr = np.array([r["frame"] for r in b_rows])
    frames = sorted(set(fr.tolist()))
    n_block = 4
    size = int(np.ceil(len(frames) / n_block))
    blocks = [set(frames[i * size:(i + 1) * size]) for i in range(n_block)]
    blocks = [x for x in blocks if x]
    per_seed = []
    for seed in SEEDS:
        pred = np.full(len(Yb), np.nan)
        for k, blk in enumerate(blocks):
            te = np.array([f in blk for f in fr]); tr = ~te
            Xtr = np.concatenate([Xa, Xb[tr]]); Ytr = np.concatenate([Ya, Yb[tr]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            torch.manual_seed(seed * 10 + k)
            m = MLP(Xtr.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt, yt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(Ytr)
            for _ in range(300):
                m.train()
                perm = torch.randperm(len(Ytr))
                for i in range(0, len(Ytr), 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(m(xt[j]), yt[j]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                pred[te] = m(torch.from_numpy((Xb[te] - mu) / sd)).numpy()
        per_seed.append(pred)
    return b_rows, per_seed


def cell_stats(rows, preds, y, mask):
    """对给定掩码算 MAE 与相关（3 种子均值）。"""
    from scipy.stats import spearmanr
    if mask.sum() < MIN_N:
        return {"n": int(mask.sum()), "judged": False, "note": "样本不足，不判"}
    maes, cors = [], []
    for p in preds:
        maes.append(float(np.abs(p[mask] - y[mask]).mean()))
        if np.ptp(p[mask]) > 0 and np.ptp(y[mask]) > 0:
            cors.append(float(spearmanr(p[mask], y[mask]).statistic))
    return {"n": int(mask.sum()), "judged": True,
            "mae": round(float(np.mean(maes)), 4),
            "spearman": round(float(np.mean(cors)), 4) if cors else None}


def main() -> int:
    torch.set_num_threads(2)
    a = load()
    b = load_s8("s8b_labels.json")
    print(f"A {len(a)} | S8b {len(b)}")

    # ---------- 场景 A 同场景 ----------
    rows_a, preds_a = oof_predict(a)
    ya = np.array([r["soft_f1"] for r in rows_a])
    ok = np.isfinite(preds_a[0])
    rows_a = [r for r, o in zip(rows_a, ok) if o]
    preds_a = [p[ok] for p in preds_a]
    ya = ya[ok]
    print(f"[A] 折外样本 {len(rows_a)}")

    # ---------- 双场景（S8 留出）----------
    rows_b, preds_b = oof_predict(a, b, use_b=True)
    yb = np.array([r["soft_f1"] for r in rows_b])
    okb = np.isfinite(preds_b[0])
    rows_b = [r for r, o in zip(rows_b, okb) if o]
    preds_b = [p[okb] for p in preds_b]
    yb = yb[okb]
    print(f"[B] 留出样本 {len(rows_b)}")

    # ---------- 全局四条 ----------
    from scipy.stats import spearmanr
    def glob(rows, preds, y):
        fr = np.array([r["frame"] for r in rows])
        maes, within, cross = [], [], []
        for p in preds:
            maes.append(float(np.abs(p - y).mean()))
            within.append(float(np.median([spearmanr(p[fr == f], y[fr == f]).statistic
                                           for f in np.unique(fr)
                                           if np.ptp(p[fr == f]) > 0 and np.ptp(y[fr == f]) > 0])))
            if np.ptp(p) > 0:
                cross.append(float(spearmanr(p, y).statistic))
        return {"mae": round(float(np.mean(maes)), 4),
                "frame_spearman": round(float(np.mean(within)), 4),
                "cross_frame_spearman": round(float(np.mean(cross)), 4)}

    gA = glob(rows_a, preds_a, ya)
    gB = glob(rows_b, preds_b, yb)

    # G-B 配对区间（MAE 差：模型 vs 常数均值，按帧 block bootstrap）
    def paired_ci(rows, preds, y, n_boot=2000):
        fr = np.array([r["frame"] for r in rows])
        frames = np.unique(fr)
        rng = np.random.default_rng(0)
        diffs = []
        base = np.zeros(len(y))
        for f in frames:
            m = fr == f
            base[m] = y[m].mean()
        err_model = np.abs(preds[0] - y)
        err_base = np.abs(base - y)
        for _ in range(n_boot):
            pick = rng.choice(frames, len(frames), replace=True)
            idx = np.concatenate([np.where(fr == f)[0] for f in pick])
            diffs.append(float(err_base[idx].mean() - err_model[idx].mean()))
        diffs = np.sort(diffs)
        return {"mean_diff": round(float(np.mean(diffs)), 4),
                "ci95": [round(float(diffs[int(0.025 * n_boot)]), 4),
                         round(float(diffs[int(0.975 * n_boot)]), 4)]}

    ci_a = paired_ci(rows_a, preds_a, ya)
    ci_b = paired_ci(rows_b, preds_b, yb)

    # G-D 每 k 段
    def by_k(rows, preds, y):
        ks = np.array([len(r["slots"]) for r in rows])
        bands = {"k≤4": ks <= 4, "5–9": (ks >= 5) & (ks <= 9),
                 "10–19": (ks >= 10) & (ks <= 19), "k≥20": ks >= 20}
        out = {}
        for name, m in bands.items():
            if m.sum() < MIN_N:
                out[name] = {"n": int(m.sum()), "judged": False}
                continue
            out[name] = {"n": int(m.sum()),
                         "mae": round(float(np.mean([float(np.abs(p[m] - y[m]).mean()) for p in preds])), 4)}
        return out

    kA = by_k(rows_a, preds_a, ya)
    kB = by_k(rows_b, preds_b, yb)

    # ---------- 分层审计 ----------
    def stratify(rows, preds, y, dims):
        res = {}
        for dim_name, fn in dims.items():
            groups = defaultdict(list)
            for i, r in enumerate(rows):
                groups[fn(r)].append(i)
            cells = {}
            for gname, idx in sorted(groups.items()):
                m = np.zeros(len(rows), bool); m[idx] = True
                cells[gname] = cell_stats(rows, preds, y, m)
            res[dim_name] = cells
        return res

    dims = {
        "预算层": lambda r: str(r["layer"]),
        "源组合": src_combo,
        "块数段": lambda r: kband(len(r["slots"])),
        "候选族": lambda r: str(r.get("sampler", r.get("kind", "unknown"))),
    }
    stA = stratify(rows_a, preds_a, ya, dims)
    stB = stratify(rows_b, preds_b, yb, {"预算层": lambda r: str(r["layer"]), "源组合": src_combo,
                                         "块数段": lambda r: kband(len(r["slots"])),
                                         "候选族": lambda r: str(r.get("sampler", "unknown"))})

    # H-1/H-2 判定 + 最差三格
    def judge(st, overall_mae, tag):
        fails, worst = [], []
        for dim, cells in st.items():
            for gname, c in cells.items():
                if not c.get("judged"):
                    continue
                h1 = c["mae"] <= overall_mae * 1.5
                h2 = (c["spearman"] is None) or (c["spearman"] >= 0.50)
                c["H1_ok"] = bool(h1); c["H2_ok"] = bool(h2)
                worst.append((f"{tag}/{dim}/{gname}", c["mae"], c["n"]))
                if not (h1 and h2):
                    fails.append({"cell": f"{tag}/{dim}/{gname}", "mae": c["mae"],
                                  "spearman": c["spearman"], "n": c["n"],
                                  "H1_ok": bool(h1), "H2_ok": bool(h2)})
        worst.sort(key=lambda x: -x[1])
        return fails, [{"cell": w[0], "mae": w[1], "n": w[2]} for w in worst[:3]]

    failsA, worstA = judge(stA, gA["mae"], "A")
    failsB, worstB = judge(stB, gB["mae"], "B")

    out = {
        "n_A": len(rows_a), "n_B": len(rows_b),
        "global": {"A": gA, "B": gB},
        "G_A_ok": gA["frame_spearman"] >= 0.70,
        "G_B_paired_A": ci_a, "G_B_paired_B": ci_b,
        "G_B_ok_A": ci_a["ci95"][0] > 0, "G_B_ok_B": ci_b["ci95"][0] > 0,
        "G_C_ok_A": gA["cross_frame_spearman"] >= 0.60,
        "G_C_ok_B": gB["cross_frame_spearman"] >= 0.60,
        "G_D_by_k": {"A": kA, "B": kB},
        "stratified": {"A": stA, "B": stB},
        "H_fails": {"A": failsA, "B": failsB},
        "worst3": {"A": worstA, "B": worstB},
        "criteria": {"只认准确度": True, "MIN_N": MIN_N, "H1": "MAE ≤ 整体×1.5", "H2": "相关 ≥0.50"},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"global": out["global"], "G_A_ok": out["G_A_ok"],
                      "G_B_paired_A": ci_a, "G_B_paired_B": ci_b,
                      "G_C_ok_A": out["G_C_ok_A"], "G_C_ok_B": out["G_C_ok_B"],
                      "H_fails_A": len(failsA), "H_fails_B": len(failsB),
                      "worst3_A": worstA, "worst3_B": worstB},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
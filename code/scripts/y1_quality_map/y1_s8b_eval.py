#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.8 裁决：扩富候选到 40 帧后，按预注册 E1/E2/E3 三条判据评估。

评测：S8 的 40 帧按时间切 5 个连续块，**块间留 3 个采样帧（≈24 原始帧）隔离带**；
训练 = 场景 A 全量 + S8 训练块；测试 = S8 留出块。3 个种子。
同时按预注册要求，在 S8 内部先用原来的 12 帧算一份基线。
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
from y1_setnet import load  # noqa: E402
from y1_pool_audit import MLP, build, pool_stats  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_s8b_eval.json"
BUD = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
SEEDS = (0, 1, 2)


def load_s8(name):
    rows = []
    for r in json.load(open(P / f"results/s9v4/{name}", encoding="utf-8"))["rows"]:
        r["frame"] = int(r["frame"]); r["soft_f1"] = float(r["soft_f1"])
        r["budget"] = BUD[str(r["layer"])]
        rows.append(r)
    return rows


def metrics(rows, pred):
    from scipy.stats import spearmanr
    y = np.array([r["soft_f1"] for r in rows])
    fr = np.array([r["frame"] for r in rows])
    lay = np.array([str(r["layer"]) for r in rows])
    within = [float(spearmanr(pred[fr == f], y[fr == f]).statistic)
              for f in np.unique(fr) if np.ptp(pred[fr == f]) > 0 and np.ptp(y[fr == f]) > 0]
    reg, hit = [], []
    for f in np.unique(fr):
        for L in np.unique(lay):
            m = (fr == f) & (lay == L)
            if m.sum() < 2 or np.ptp(y[m]) == 0:
                continue
            best = float(y[m].max()); pick = float(y[m][int(np.argmax(pred[m]))])
            reg.append(best - pick); hit.append(1.0 if pick >= best - 1e-9 else 0.0)
    # 成对（差一块、块数不同）
    byf = defaultdict(list)
    for i, r in enumerate(rows):
        byf[r["frame"]].append(i)
    agree = tot = 0
    for f, ids in byf.items():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ia, ib = ids[a], ids[b]
                sa = {tuple(s[:4]) for s in rows[ia]["slots"]}
                sb = {tuple(s[:4]) for s in rows[ib]["slots"]}
                if len(sa ^ sb) != 2 or len(sa) == len(sb):
                    continue
                dy = rows[ia]["soft_f1"] - rows[ib]["soft_f1"]; dp = pred[ia] - pred[ib]
                if abs(dy) < 1e-9 or abs(dp) < 1e-12:
                    continue
                tot += 1; agree += int(np.sign(dy) == np.sign(dp))
    return {"frame_spearman": round(float(np.median(within)), 4) if within else None,
            "mae": round(float(np.abs(pred - y).mean()), 4),
            "top1_regret": round(float(np.mean(reg)), 4) if reg else None,
            "top1_hit": round(float(np.mean(hit)), 4) if hit else None,
            "pair_agreement": round(agree / tot, 4) if tot else None,
            "pair_n": tot, "n": len(rows)}


def run_cv(a_rows, b_rows, embargo_blocks=3, n_block=5):
    # 池特征必须按场景各自算：两场景帧号会相撞（A 140–239 vs S8 0–312），
    # 合在一起算会把 A 与 S8 同号帧的块并池，energy/n_tiles 相对误差可达 50%+
    pool_a = pool_stats(a_rows)
    pool_b = pool_stats(b_rows)
    Xa, Ya = build(a_rows, pool_a)
    Xb, Yb = build(b_rows, pool_b)
    fr_b = np.array([r["frame"] for r in b_rows])
    frames = sorted(set(fr_b.tolist()))
    size = int(np.ceil(len(frames) / n_block))
    blocks = [set(frames[i * size:(i + 1) * size]) for i in range(n_block)]
    blocks = [b for b in blocks if b]  # 帧数不足 n_block*size 时末尾块为空，必须跳过
    per_seed = []
    for seed in SEEDS:
        preds, idxs = [], []
        for k, blk in enumerate(blocks):
            lo, hi = min(blk), max(blk)
            gap = set()
            for f in frames:
                if f in blk:
                    continue
                # 隔离带：块前后各 3 个采样帧
                pos = frames.index(f)
                near = any(abs(pos - frames.index(x)) <= embargo_blocks for x in blk)
                if near:
                    gap.add(f)
            te = np.array([r["frame"] in blk for r in b_rows])
            tr = np.array([(r["frame"] not in blk) and (r["frame"] not in gap) for r in b_rows])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            Xtr = np.concatenate([Xa, Xb[tr]]); Ytr = np.concatenate([Ya, Yb[tr]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            torch.manual_seed(seed * 100 + k)
            m = MLP(Xtr.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt, yt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(Ytr)
            for _ in range(400):
                m.train()
                perm = torch.randperm(len(Ytr))
                for i in range(0, len(Ytr), 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(m(xt[j]), yt[j]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                preds.append(m(torch.from_numpy((Xb[te] - mu) / sd)).numpy())
            idxs.append(np.where(te)[0])
        if not preds:
            continue
        p = np.concatenate(preds); ii = np.concatenate(idxs)
        sub = [b_rows[i] for i in ii]
        per_seed.append({"seed": seed, **metrics(sub, p)})
        print(f"  seed {seed}: {per_seed[-1]}", flush=True)
    return per_seed


def main() -> int:
    torch.set_num_threads(2)
    a = load()
    b40 = load_s8("s8b_labels.json")
    b12 = load_s8("s8_labels.json")

    print(f"A {len(a)} 条 | S8-40帧 {len(b40)} 条 / {len({r['frame'] for r in b40})} 帧 | S8-12帧 {len(b12)} 条")
    print("[40 帧]")
    r40 = run_cv(a, b40)
    print("[12 帧基线]")
    r12 = run_cv(a, b12)

    def agg(v, k):
        xs = [s[k] for s in v if s[k] is not None]
        return {"mean": round(float(np.mean(xs)), 4), "std": round(float(np.std(xs)), 4)} if xs else None

    keys = ("frame_spearman", "mae", "top1_regret", "top1_hit", "pair_agreement")
    s40 = {k: agg(r40, k) for k in keys}
    s12 = {k: agg(r12, k) for k in keys}
    crit = {"E1_frame_spearman>=0.75": (s40["frame_spearman"]["mean"] >= 0.75),
            "E2_top1_hit>=0.50": (s40["top1_hit"]["mean"] >= 0.50),
            "E3_pair_agreement>=0.70": (s40["pair_agreement"]["mean"] >= 0.70)}
    out = {"n40": len(b40), "n12": len(b12), "folds_40": r40, "folds_12": r12,
           "summary_40": s40, "summary_12": s12, "criteria": crit,
           "all_pass": all(crit.values())}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"summary_40": s40, "summary_12": s12, "criteria": crit}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

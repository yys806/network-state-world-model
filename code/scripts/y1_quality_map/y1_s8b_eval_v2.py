#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.8 重跑（池特征按场景各自算之后）：同协议、同门槛，40 帧与 12 帧基线一起跑。

协议与预注册一致：blocked CV 5 连续块 + 块前后各 3 个采样帧隔离带 + 3 种子；
训练 = 场景 A 全量 + S8 训练块，测试 = S8 留出块。
差别只有一处：候选池特征不再把 A 与 S8 同号帧合并（原 run_cv 的 bug）。

同时补报两项预注册没写、但判决必须看的事后探索指标（不参与 E1/E2/E3 判决）：
  · 差距缩小比例 1 - 遗憾/随机遗憾（与候选数无关，可跨设定比）
  · pick 的真实百分位（U 选中的子集在本帧真值排序里的位置，0.5≈随机）
  · Recall@m：真最优是否落在 U 前 m 名（m=1,3,5,10,20）
  · 成对一致率拆成两类：换块（等大小、对称差 2）/ 增删一块（不等大小、对称差 2）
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
from y1_s8b_eval import load_s8  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_s8b_eval_v2.json"
SEEDS = (0, 1, 2)
MS = (1, 3, 5, 10, 20)


def metrics(rows, pred, fr, n_block):
    from scipy.stats import spearmanr
    y = np.array([r["soft_f1"] for r in rows])
    within = [float(spearmanr(pred[fr == f], y[fr == f]).statistic)
              for f in np.unique(fr) if np.ptp(pred[fr == f]) > 0 and np.ptp(y[fr == f]) > 0]

    # 每帧一组（S8 只有 40k 一层）
    reg, hit, pct, rec = [], [], [], {m: [] for m in MS}
    rng = np.random.default_rng(0)
    rand_reg = []
    for f in np.unique(fr):
        m = fr == f
        yy, pp = y[m], pred[m]
        if len(yy) < 2 or np.ptp(yy) == 0:
            continue
        best = float(yy.max())
        pick = float(yy[int(np.argmax(pp))])
        reg.append(best - pick)
        hit.append(1.0 if pick >= best - 1e-9 else 0.0)
        # pick 的真实百分位（0=最差，1=最好）
        pct.append(float((yy < pick).mean() + 0.5 * (yy == pick).mean()))
        order = np.argsort(-pp)
        for mm in MS:
            rec[mm].append(1.0 if yy[order[:mm]].max() >= best - 1e-9 else 0.0)
        rand_reg.append(best - float(rng.choice(yy)))

    # 成对一致率：两类分开
    byf = defaultdict(list)
    for i, r in enumerate(rows):
        byf[r["frame"]].append(i)
    ag = {"swap": [0, 0], "adddrop": [0, 0]}
    for f, ids in byf.items():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ia, ib = ids[a], ids[b]
                sa = {tuple(s[:4]) for s in rows[ia]["slots"]}
                sb = {tuple(s[:4]) for s in rows[ib]["slots"]}
                if len(sa ^ sb) != 2:
                    continue
                kind = "swap" if len(sa) == len(sb) else "adddrop"
                dy = rows[ia]["soft_f1"] - rows[ib]["soft_f1"]
                dp = pred[ia] - pred[ib]
                if abs(dy) < 1e-9 or abs(dp) < 1e-12:
                    continue
                ag[kind][1] += 1
                ag[kind][0] += int(np.sign(dy) == np.sign(dp))

    tot_ag = sum(v[0] for v in ag.values()); tot_n = sum(v[1] for v in ag.values())
    return {
        "frame_spearman": round(float(np.median(within)), 4) if within else None,
        "mae": round(float(np.abs(pred - y).mean()), 4),
        "top1_regret": round(float(np.mean(reg)), 4) if reg else None,
        "top1_hit": round(float(np.mean(hit)), 4) if hit else None,
        "pick_pct": round(float(np.median(pct)), 4) if pct else None,
        "rand_regret": round(float(np.mean(rand_reg)), 4) if rand_reg else None,
        "gap_closed": round(1 - float(np.mean(reg)) / float(np.mean(rand_reg)), 4) if reg else None,
        "pair_agreement": round(tot_ag / tot_n, 4) if tot_n else None,
        "pair_n": tot_n,
        "pair_swap": round(ag["swap"][0] / ag["swap"][1], 4) if ag["swap"][1] else None,
        "pair_swap_n": ag["swap"][1],
        "pair_adddrop": round(ag["adddrop"][0] / ag["adddrop"][1], 4) if ag["adddrop"][1] else None,
        "pair_adddrop_n": ag["adddrop"][1],
        **{f"recall@{mm}": round(float(np.mean(rec[mm])), 4) for mm in MS if rec[mm]},
        "n": len(rows), "n_frames_eval": len(reg),
    }


def run_cv(a_rows, b_rows, n_block=5, embargo=3):
    pool_a = pool_stats(a_rows)
    pool_b = pool_stats(b_rows)
    Xa, Ya = build(a_rows, pool_a)
    Xb, Yb = build(b_rows, pool_b)
    fr = np.array([r["frame"] for r in b_rows])
    frames = sorted(set(fr.tolist()))
    size = int(np.ceil(len(frames) / n_block))
    blocks = [set(frames[i * size:(i + 1) * size]) for i in range(n_block)]
    blocks = [b for b in blocks if b]
    pos = {f: i for i, f in enumerate(frames)}
    per_seed = []
    for seed in SEEDS:
        preds, idxs = [], []
        for k, blk in enumerate(blocks):
            gap = {f for f in frames if f not in blk
                   and any(abs(pos[f] - pos[x]) <= embargo for x in blk)}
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
        rec = {"seed": seed, **metrics(sub, p, np.array([r["frame"] for r in sub]), n_block)}
        per_seed.append(rec)
        print(f"  seed {seed}: {rec}", flush=True)
    return per_seed


def agg(v, k):
    xs = [s[k] for s in v if s.get(k) is not None]
    return {"mean": round(float(np.mean(xs)), 4), "std": round(float(np.std(xs)), 4)} if xs else None


def main() -> int:
    torch.set_num_threads(3)
    a = load()
    b40 = load_s8("s8b_labels.json")
    b12 = load_s8("s8_labels.json")
    print(f"A {len(a)} | S8-40 {len(b40)}/{len({r['frame'] for r in b40})}帧 | "
          f"S8-12 {len(b12)}/{len({r['frame'] for r in b12})}帧")
    print("[40 帧 · 池特征已按场景分开]")
    r40 = run_cv(a, b40)
    print("[12 帧基线 · 同协议]")
    r12 = run_cv(a, b12)

    keys = ("frame_spearman", "mae", "top1_regret", "top1_hit", "pick_pct",
            "gap_closed", "pair_agreement", "pair_swap", "pair_adddrop",
            "recall@1", "recall@3", "recall@5", "recall@10", "recall@20")
    s40 = {k: agg(r40, k) for k in keys}
    s12 = {k: agg(r12, k) for k in keys}
    crit = {"E1_frame_spearman>=0.75": bool(s40["frame_spearman"]["mean"] >= 0.75),
            "E2_top1_hit>=0.50": bool(s40["top1_hit"]["mean"] >= 0.50),
            "E3_pair_agreement>=0.70": bool(s40["pair_agreement"]["mean"] >= 0.70)}
    out = {"note": "池特征按场景各自算（修 A 与 S8 帧号相撞）；预注册 E1/E2/E3 判据不变；"
                   "pick_pct/gap_closed/recall@m/pair_swap/pair_adddrop 为事后探索指标，不参与判决",
           "protocol": "blocked CV 5 连续块 + 块前后各 3 采样帧隔离带 + 3 种子；训练=A 全量+S8 训练块",
           "n40": len(b40), "n12": len(b12),
           "folds_40": r40, "folds_12": r12,
           "summary_40": s40, "summary_12": s12, "criteria": crit,
           "all_pass": all(crit.values())}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"summary_40": s40, "summary_12": s12, "criteria": crit,
                      "all_pass": out["all_pass"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

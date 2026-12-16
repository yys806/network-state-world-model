#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.9 Recall@m：最优解到底在不在 U 的前 m 名里（0 元，本机）。

为什么这是关键：`2.8.1` 证明 U 在 120 候选下 Top-1 命中 = 0，但**决策不一定需要 Top-1**——
可以取 U 的前 m 个送真检测器终审。真正要回答的是：
    「真最优那一组，落在 U 排序前 m 名的概率是多少？」

做法：S8 的 40 帧按时间切 4 块，留一块测试（其余 + 场景 A 训练），3 个种子；
对每个测试帧，按 U 排序取前 m，检查真值最优是否在其中。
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
OUT = P / "results/s9v4/u_recall_at_m.json"
SEEDS = (0, 1, 2)
MS = (1, 3, 5, 10, 20)


def main() -> int:
    torch.set_num_threads(2)
    a = load()
    b = load_s8("s8b_labels.json")
    pool = pool_stats(a + b)
    Xa, Ya = build(a, pool)
    Xb, Yb = build(b, pool)
    fr = np.array([r["frame"] for r in b])
    frames = sorted(set(fr.tolist()))
    n_block = 4
    size = int(np.ceil(len(frames) / n_block))
    blocks = [set(frames[i * size:(i + 1) * size]) for i in range(n_block)]
    blocks = [x for x in blocks if x]
    print(f"A {len(a)} | S8b {len(b)} / {len(frames)} 帧 | {len(blocks)} 块")

    per_seed = []
    for seed in SEEDS:
        hits = {m: [] for m in MS}
        regret_at_m = {m: [] for m in MS}
        for k, blk in enumerate(blocks):
            te = np.array([r["frame"] in blk for r in b])
            tr = ~te
            Xtr = np.concatenate([Xa, Xb[tr]]); Ytr = np.concatenate([Ya, Yb[tr]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            torch.manual_seed(seed * 10 + k)
            m_ = MLP(Xtr.shape[1])
            opt = torch.optim.Adam(m_.parameters(), lr=3e-3, weight_decay=1e-4)
            lossf = torch.nn.MSELoss()
            xt, yt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(Ytr)
            for _ in range(300):
                m_.train()
                perm = torch.randperm(len(Ytr))
                for i in range(0, len(Ytr), 64):
                    j = perm[i:i + 64]
                    opt.zero_grad(); lossf(m_(xt[j]), yt[j]).backward(); opt.step()
            m_.eval()
            with torch.no_grad():
                pred = m_(torch.from_numpy((Xb[te] - mu) / sd)).numpy()
            sub_fr = fr[te]; sub_y = Yb[te]
            for f in np.unique(sub_fr):
                sel = sub_fr == f
                y = sub_y[sel]; p = pred[sel]
                if len(y) < 2:
                    continue
                best = float(y.max())
                order = np.argsort(-p)
                for mm in MS:
                    top = y[order[:mm]]
                    hits[mm].append(1.0 if top.max() >= best - 1e-9 else 0.0)
                    regret_at_m[mm].append(best - float(top.max()))
        rec = {"seed": seed}
        for mm in MS:
            rec[f"recall@{mm}"] = round(float(np.mean(hits[mm])), 4) if hits[mm] else None
            rec[f"regret@{mm}"] = round(float(np.mean(regret_at_m[mm])), 4) if regret_at_m[mm] else None
        rec["n_frames_eval"] = len(hits[MS[0]])
        per_seed.append(rec)
        print(rec, flush=True)

    summary = {}
    for mm in MS:
        v = [s[f"recall@{mm}"] for s in per_seed if s[f"recall@{mm}"] is not None]
        g = [s[f"regret@{mm}"] for s in per_seed if s[f"regret@{mm}"] is not None]
        summary[f"@{mm}"] = {"recall_mean": round(float(np.mean(v)), 4),
                             "recall_std": round(float(np.std(v)), 4),
                             "regret_mean": round(float(np.mean(g)), 4)}
    out = {"per_seed": per_seed, "summary": summary,
           "note": "Recall@m = 真最优落在 U 前 m 名的比例；组内候选约 120"}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

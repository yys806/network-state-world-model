#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.0 可辨识性闸门（纯 CPU、0 元、不开机）。

回答一个问题：**在现有标签上，从一堆候选里"选得更好"能挣多少？**
如果连"最好的候选"都只比"能量贪心"高一点点，那么再准的估价器也没有用武之地。

数据：results/s9v2/m200v3_5layer.json（4,857 行，8 条规则 × 4 层 × 200 帧，真实 soft F1）
做法：
  1. 按 (帧, 层) 分组，取该组 8 条规则的真实 soft F1；
  2. 算三件事：best（组内最好）、greedy（能量贪心）、median（组内中位）；
  3. 可优化空间 room = best − greedy；若 room 很小则判"不可辨识"；
  4. 按 k 段（1–4 / 5–9 / ≥10）分层报；
  5. 按帧 block bootstrap 给 95% 区间。

判据（冻结版 2.6.3）：room 相对"随机选"的遗憾降幅 ≥30%，且区间下界 > 0。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict

import numpy as np

P = str(_repo / "code/artifacts/experiments/legacy-replay")
LAB = f"{P}/results/s9v2/m200v3_5layer.json"
OUT = f"{P}/results/s9v4/identifiability.json"

SEGS = [("k1-4", 1, 4), ("k5-9", 5, 9), ("k10+", 10, 999)]


def seg_of(k):
    for name, lo, hi in SEGS:
        if lo <= k <= hi:
            return name
    return "k10+"


def main() -> int:
    rows = json.load(open(LAB, encoding="utf-8"))["rows"]
    rows = [r for r in rows if r.get("slots")]

    # 按 (帧, 层) 聚合
    grp = defaultdict(list)
    for r in rows:
        grp[(int(r["frame"]), str(r["layer"]))].append(r)

    recs = []
    for (f, layer), rs in grp.items():
        kinds = {r["kind"]: float(r["soft_f1"]) for r in rs}
        if "greedy" not in kinds or len(kinds) < 3:
            continue
        vals = np.array(list(kinds.values()))
        k = len(rs[0]["slots"])
        best = float(vals.max())
        greedy = float(kinds["greedy"])
        med = float(np.median(vals))
        recs.append({"frame": f, "layer": layer, "k": k, "seg": seg_of(k),
                     "best": best, "greedy": greedy, "median": med,
                     "best_kind": max(kinds, key=kinds.get),
                     "room_vs_greedy": best - greedy,
                     "room_vs_median": best - med})

    if not recs:
        print("没有可用组"); return 1

    def summarise(sub, name):
        if not sub:
            return None
        room_g = np.array([x["room_vs_greedy"] for x in sub])
        room_m = np.array([x["room_vs_median"] for x in sub])
        greedy_is_best = float(np.mean([x["room_vs_greedy"] <= 1e-9 for x in sub]))
        # 按帧 block bootstrap（同帧多层的样本要一起抽）
        byframe = defaultdict(list)
        for i, x in enumerate(sub):
            byframe[x["frame"]].append(i)
        frames = sorted(byframe)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(frames), len(frames))
            idx = [i for p in pick for i in byframe[frames[p]]]
            bs.append(float(room_g[idx].mean()))
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {
            "n_groups": len(sub), "n_frames": len(frames),
            "room_vs_greedy_mean": round(float(room_g.mean()), 4),
            "room_vs_greedy_median": round(float(np.median(room_g)), 4),
            "room_vs_greedy_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "room_vs_greedy_p90": round(float(np.percentile(room_g, 90)), 4),
            "room_vs_median_mean": round(float(room_m.mean()), 4),
            "greedy_is_best_frac": round(greedy_is_best, 4),
        }

    segs = {}
    for name, lo, hi in SEGS:
        sub = [x for x in recs if x["seg"] == name]
        s = summarise(sub, name)
        if s:
            cnt = defaultdict(int)
            for x in sub:
                cnt[x["best_kind"]] += 1
            s["best_kind_top3"] = sorted(cnt.items(), key=lambda kv: -kv[1])[:3]
            segs[name] = s

    allx = summarise(recs, "all")
    cnt = defaultdict(int)
    for x in recs:
        cnt[x["best_kind"]] += 1
    allx["best_kind_top3"] = sorted(cnt.items(), key=lambda kv: -kv[1])[:3]

    out = {"n_groups": len(recs), "n_frames": len({x["frame"] for x in recs}),
           "note": "只用已有 8 条规则的真实 soft F1；'best' 是 8 条规则内最好，"
                   "故 room 是决策空间的**下界**（更多候选只会更大）",
           "all": allx, "by_k_segment": segs}
    import os
    os.makedirs(f"{P}/results/s9v4", exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

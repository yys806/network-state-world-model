#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.1：τ 表的天花板分析（GPT + Gemini 一致指定的第一道判据）

问题：帧级自适应 τ 值不值得做？
判据（两家一致）：若「逐帧偷看答案的最优 τ」相对「该预算最优固定 τ」的增益 < 1.0 点，
               就放弃帧级自适应，直接转逐块非均匀截断。

做法：
  1. 从 tau_sweep_tpfp.pkl 取出每策略、每阈值、每帧的 tp/fp 计数；
  2. 定义一个**逐帧可比**的代理分（AP 本身是跨帧排序量，不能逐帧算）：
         score_f(τ) = TP_f(τ, IoU=0.5) − λ · FP_f(τ, IoU=0.5)，λ=1.2（沿用 2.1.17 定稿）
  3. oracle：每帧选使 score_f 最大的 τ，把这些帧的 tp/fp 拼起来，用官方口径重算 AP；
  4. 对照：同一预算下最优的单一固定 τ（表里直接读）；
  5. 输出每个预算的 oracle − 固定 的差值，以及每帧所选 τ 的分布。

注意：这是「在逐帧代理分上偷看答案」的天花板，不等于真实 AP 的逐帧最优（不可定义）。
      论文里若引用，必须写成「以 TP−λFP 为逐帧判据的 oracle」。
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.utils import eval_utils                             # noqa: E402


def ap_of(tp, fp, gt, scores, tag):
    sp = f"/root/ckpt/oracle_{tag}"
    os.makedirs(sp, exist_ok=True)
    st = {"tp": tp, "fp": fp, "gt": gt, "score": scores}
    res = eval_utils.eval_final_results(st, sp)
    vals = list(res) if isinstance(res, (tuple, list)) else [res]
    aps = [v for v in vals if isinstance(v, (int, float))]
    a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
    scale = 1.0 if max(a) > 1.0 else 100.0
    return tuple(round(x * scale, 4) for x in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", default="/root/ckpt/tau_sweep_tpfp.pkl")
    ap.add_argument("--table", default="/root/ckpt/tau_sweep.json")
    ap.add_argument("--lam", type=float, default=1.2)
    ap.add_argument("--out", default="/root/ckpt/oracle_gate.json")
    args = ap.parse_args()

    d = pickle.load(open(args.pickle, "rb"))
    stats = d["stats"]
    tab = json.load(open(args.table, encoding="utf-8"))
    taus = tab["taus"]
    budgets = tab["budgets"]

    res = {}
    for B in budgets:
        keys = [f"B{B//1024}_t{t}" for t in taus]
        keys = [k for k in keys if k in stats]
        if not keys:
            continue
        n = len(stats[keys[0]][0.5]["tp"])

        # 逐帧代理分
        sel = []
        for f in range(n):
            best_t, best_s = None, -1e9
            for k in keys:
                tp = stats[k][0.5]["tp"][f]
                fp = stats[k][0.5]["fp"][f]
                s = tp - args.lam * fp
                if s > best_s:
                    best_s, best_t = s, k
            sel.append(best_t)

        for th in (0.3, 0.5, 0.7):
            tp, fp, sc = [], [], []
            gt = None
            for f in range(n):
                k = sel[f]
                tp.append(stats[k][th]["tp"][f])
                fp.append(stats[k][th]["fp"][f])
                sc.append(stats[k][th]["score"][f])
                gt = stats[k][th]["gt"]
            if th == 0.5:
                a_or = ap_of(tp, fp, gt, sc, f"B{B//1024}")

        # 同预算最优固定 τ
        fixed = max(((t, tab["results"][f"B{B//1024}_t{t}"]["AP50"]) for t in taus
                     if f"B{B//1024}_t{t}" in tab["results"]), key=lambda x: x[1])
        cnt = Counter(sel)
        dist = {k: round(v / n, 3) for k, v in sorted(cnt.items())}
        res[str(B)] = {
            "oracle_AP50": a_or[1],
            "best_fixed_tau": fixed[0],
            "best_fixed_AP50": fixed[1],
            "gap": round(a_or[1] - fixed[1], 4),
            "tau_distribution": dist,
            "frames": n,
        }
        print(f"\n{B//1024} KB: 固定最优 τ={fixed[0]:g} → {fixed[1]:.2f} | "
              f"oracle → {a_or[1]:.2f} | **差 {a_or[1]-fixed[1]:+.2f}**", flush=True)
        print("   每帧选中 τ 的分布:", dist, flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"lambda": args.lam, "per_budget": res}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")
    print("\n判据（GPT+Gemini 一致）：任一预算差 ≥ 1.0 点才继续做帧级自适应；"
          "全部 < 1.0 就转逐块非均匀截断。")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.1 天花板判据（修正版，2026-11-30）

原版 oracle_gate.py 的致命 bug：把「预测框索引」当「帧索引」
    n = len(stats[k][0.5]["tp"])       # 这是总预测框数（如 8161），不是帧数
    for f in range(n): tp = stats[k][0.5]["tp"][f]   # 取第 f 个框，不是第 f 帧
不同策略框数不同 → 按同一索引跨策略取值必然错位行；gt 还取了「最后一个策略的全量 GT」。
2.3.0 档记录「脚本报 IndexError，算不出来」正是此因，因此**没有错误结论被采用**。

本版改为按帧聚合：
  1. 帧数取自 info[k]（逐帧记录），不再用 tp 长度；
  2. 每帧的 TP/FP 数 = sum(tp[seg]) / sum(fp[seg])（tp/fp 是 0/1 标记列表）；
  3. oracle 每帧选使 score=TP−λFP 最大的策略，再按帧顺序拼接该策略真实的 tp/fp 切片；
  4. gt 按所选帧逐帧累加（不是取某个策略的全量 gt）。

判据（GPT+Gemini 原定，不改）：oracle 相对该预算最优固定 τ 的增益 < 1.0 点 → 放弃帧级自适应。
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter


def ap_of(tp, fp, gt, scores, tag):
    """延迟导入 opencood：本地无 GPU/无 opencood 时也能 import 本模块做单测。"""
    sys.path.insert(0, "/root/code")
    import opencood.utils.eval_utils as eval_utils
    sp = f"/root/ckpt/oracle_{tag}"
    os.makedirs(sp, exist_ok=True)
    st = {"tp": tp, "fp": fp, "gt": gt, "score": scores}
    res = eval_utils.eval_final_results(st, sp)
    vals = list(res) if isinstance(res, (tuple, list)) else [res]
    aps = [v for v in vals if isinstance(v, (int, float))]
    a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
    scale = 1.0 if max(a) > 1.0 else 100.0
    return tuple(round(x * scale, 4) for x in a)


def frame_tp_fp(stats_k, th, rec):
    """某策略某帧的 (TP 数, FP 数)。tp/fp 是每个预测框的 0/1 标记，必须 sum。"""
    a0, a1 = rec["seg"][th]
    return int(sum(stats_k[th]["tp"][a0:a1])), int(sum(stats_k[th]["fp"][a0:a1]))


def choose_oracle(stats, info, keys, lam):
    """逐帧选 score=TP−λFP 最大的策略，返回 [(策略, 帧号), ...] 与选择分布。

    info[k] 必须是「每帧一条」的 list。若某个 pkl 里 info 是 dict（策略名→list），
    调用方应先把它按策略摊平成 info[k] = list 再传进来。
    """
    nframe = len(info[keys[0]])
    for k in keys:                      # 所有策略必须同帧数，否则下标不可比
        assert len(info[k]) == nframe, f"{k} 帧数 {len(info[k])} != {nframe}"
    sel = []
    for fi in range(nframe):
        best_k, best_s = None, None
        for k in keys:
            tp, fp = frame_tp_fp(stats[k], 0.5, info[k][fi])
            s = tp - lam * fp
            if best_s is None or s > best_s:
                best_s, best_k = s, k
        sel.append((best_k, fi))
    return sel


def build_oracle_series(stats, info, sel, th):
    """按帧顺序拼接所选策略的 tp/fp 切片，gt 逐帧累加。"""
    tp, fp, gt = [], [], 0
    for k, fi in sel:
        rec = info[k][fi]
        a0, a1 = rec["seg"][th]
        tp += list(stats[k][th]["tp"][a0:a1])
        fp += list(stats[k][th]["fp"][a0:a1])
        gt += int(rec["gt"])
    return tp, fp, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", default="/root/ckpt/tau_sweep_tpfp.pkl")
    ap.add_argument("--table", default="/root/ckpt/tau_sweep.json")
    ap.add_argument("--lam", type=float, default=1.2)
    ap.add_argument("--out", default="/root/ckpt/oracle_gate.json")
    args = ap.parse_args()

    d = pickle.load(open(args.pickle, "rb"))
    stats = d["stats"]
    info = d.get("info")
    if info is None:
        sys.exit("★pkl 里没有 info（逐帧 seg），无法按帧聚合。"
                 "需要用生成该 pkl 的脚本补上 info，或改用带 info 的版本。")
    tab = json.load(open(args.table, encoding="utf-8"))
    taus, budgets = tab["taus"], tab["budgets"]

    res = {}
    for B in budgets:
        keys = [k for k in (f"B{B//1024}_t{t}" for t in taus) if k in stats and k in info]
        if not keys:
            continue
        sel = choose_oracle(stats, info, keys, args.lam)
        nframe = len(sel)

        a_or = None
        for th in (0.3, 0.5, 0.7):
            tp, fp, gt = build_oracle_series(stats, info, sel, th)
            r = ap_of(tp, fp, gt, [0.0] * len(tp), f"B{B//1024}_{th}")
            if th == 0.5:
                a_or = r

        fixed = max(((t, tab["results"][f"B{B//1024}_t{t}"]["AP50"]) for t in taus
                     if f"B{B//1024}_t{t}" in tab["results"]), key=lambda x: x[1])
        assert a_or is not None, "0.5 阈值的 oracle AP 未算出"
        cnt = Counter(k for k, _ in sel)
        dist = {k: round(v / nframe, 3) for k, v in sorted(cnt.items())}
        res[str(B)] = {
            "oracle_AP30/50/70": a_or,
            "oracle_AP50": a_or[1],
            "best_fixed_tau": fixed[0],
            "best_fixed_AP50": fixed[1],
            "gap": round(a_or[1] - fixed[1], 4),
            "tau_distribution": dist,
            "frames": nframe,          # ★真帧数，不再误报成框数
        }
        print(f"\n{B//1024} KB: 固定最优 τ={fixed[0]:g} → {fixed[1]:.2f} | "
              f"oracle → {a_or[1]:.2f} | **差 {a_or[1]-fixed[1]:+.2f}** (帧数 {nframe})", flush=True)
        print("   每帧选中 τ 的分布:", dist, flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"lambda": args.lam, "per_budget": res}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")
    print("\n判据（GPT+Gemini 一致，未改）：任一预算差 ≥ 1.0 点才继续做帧级自适应；"
          "全部 < 1.0 就转逐块非均匀截断。")


if __name__ == "__main__":
    main()

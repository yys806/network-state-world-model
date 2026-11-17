"""在「总延迟预算相同」的前提下，按价值分配各源延迟（E24）。

思路
----
官方基线：所有源一律 8 帧 → 两源合计 16 帧·源。
我们要检验的：同样 16 帧·源的总预算，重新分配会不会让 AP 更高？

三种分法
-----
  equal     —— 8/8（复刻官方，作为对照）
  corner    —— 0/16（价值最高的一路零延迟，另一路承担全部延迟）
  weighted  —— 按价值加权：价值高的延迟低，且保持总和不变

价值 v1 = 该源当帧可视目标数（Car/Cyclist/Truck）。

为什么不用「模拟真实排队」
--------------------------
已试过：2 源场景每帧产生 2.12 Mb、预算设到平均延迟 8 帧时 ρ 已逼近 1，
队列长度爆炸（实测均值 96 帧），且真实系统会丢包而非无限排队。
先把「分配」这件事单独检验清楚，排队模型留到多源场景再说。

用法
----
  python build_delay_table_v2.py --mode corner
  python build_delay_table_v2.py --mode weighted
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics

import yaml

VAL_ROOT = r"D:\shen\PKU\PIJWM\code\artifacts\v2u4real\val\2025-07-17-17-42_7"
OUT_DIR = r"D:\shen\PKU\PIJWM\code\artifacts\delay_tables"
OBJ_TYPES = {"Car", "Cyclist", "Truck"}
BUDGET_TOTAL = 16      # 两源合计的延迟预算（帧·源），与官方 8+8 对齐


def load_targets(yaml_path):
    with open(yaml_path, encoding="utf-8") as f:
        y = yaml.safe_load(f) or {}
    return sum(1 for v in (y.get("vehicles") or {}).values()
               if (v or {}).get("obj_type") in OBJ_TYPES)


def collect_frames():
    cav_dirs = sorted(glob.glob(os.path.join(VAL_ROOT, "*", "yaml", "ouster")))
    if not cav_dirs:
        raise SystemExit(f"没找到数据目录：{VAL_ROOT}")
    per_cav = {}
    for d in cav_dirs:
        cav_id = os.path.basename(os.path.dirname(os.path.dirname(d)))
        per_cav[cav_id] = sorted(glob.glob(os.path.join(d, "*.yaml")))
    n = min(len(v) for v in per_cav.values())
    return [(i, {c: load_targets(per_cav[c][i]) for c in per_cav}) for i in range(n)]


def allocate(vals, mode):
    """给定本帧各源价值，返回 {cav: delay_frames}，总和恒为 BUDGET_TOTAL。"""
    cavs = sorted(vals)
    k = len(cavs)
    if mode == "equal":
        base = BUDGET_TOTAL // k
        return {c: base for c in cavs}
    w = {c: max(vals[c], 1e-9) for c in cavs}
    total_w = sum(w.values())
    if mode == "corner":
        best = max(cavs, key=lambda c: w[c])
        return {c: (0 if c == best else BUDGET_TOTAL) for c in cavs}
    if mode == "weighted":
        # 价值占比越高，延迟越低；总和守恒
        share = {c: w[c] / total_w for c in cavs}
        d = {c: share[c] * BUDGET_TOTAL for c in cavs}
        # 反向：价值占一半的源拿一半预算的延迟
        d = {c: BUDGET_TOTAL - d[c] * (k - 1) for c in cavs}
        # 修正总和恰好等于预算
        diff = sum(d.values()) - BUDGET_TOTAL
        d = {c: max(0.0, v - diff / k) for c, v in d.items()}
        return d
    raise SystemExit(f"未知 mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="corner", choices=["equal", "corner", "weighted"])
    args = ap.parse_args()

    frames = collect_frames()
    print(f"帧数 {len(frames)}，源 {sorted(frames[0][1])}，总预算 {BUDGET_TOTAL} 帧·源")

    rows, all_d = [], []
    for fidx, vals in frames:
        d = allocate(vals, args.mode)
        for c, dv in d.items():
            di = int(round(dv))
            rows.append((c, fidx, di, vals[c], args.mode))
            all_d.append(di)

    print(f"模式={args.mode}：延迟均值 {statistics.mean(all_d):.2f}、"
          f"中位 {statistics.median(all_d):.0f}、最大 {max(all_d)}")
    for c in sorted(frames[0][1]):
        sub = [r[2] for r in rows if r[0] == c]
        vs = [r[3] for r in rows if r[0] == c]
        print(f"  源 {c}: 延迟均值 {statistics.mean(sub):.2f}，目标数均值 {statistics.mean(vs):.2f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"delay_{args.mode}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cav_id", "frame", "delay_frames", "value", "strategy"])
        w.writerows(sorted(rows, key=lambda r: (r[1], r[0])))
    print("写出:", out)


if __name__ == "__main__":
    main()

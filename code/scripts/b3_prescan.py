# -*- coding: utf-8 -*-
"""0.3.9 B3 预扫：五档相对预算的全丢率 / 全传率 / 利用率。

按 GPT 裁定（0.3.6 执行顺序第 4 步）：**预扫只看全丢率、全传率、利用率**，
按预先写好的规则定档；不看 AP。

预登记判据（跑前写死，不许看完结果再改）：
  作废条件：某档「全丢」或「全传」的帧数 > 该档总帧数 × 30%。
  即：5 档 × 6 帧 = 每档 6 帧，单档全丢/全传帧数 > 1.8 → 即 ≥2 帧即作废。

⚠️ v2 修订（2026-11-21，按 GPT 0.3.9 裁定，留痕不删原文）：
  - p = 1.00 是**全传锚点**，不参与「全丢/全传」判据（它必然全传，用该判据必然误判）；
    锚点改为**逐帧核验是否完整发送全部候选块**。
  - 偏置改为 A+B 双口径：**逐源「发送份额 vs 候选份额」**为主，按源类型汇总为辅；
    **不以 1/N_src 判废**（数据本身各源量差 10 倍，用均匀份额必然全败）。
  - 报表一律用**总量**，不用「平均 × 帧数」（上一版因此产生 5 B 取整差）。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_core import bias_report, select_blocks

_HERE = os.path.dirname(os.path.abspath(__file__))
_ART_ROOT = os.path.join(os.path.dirname(_HERE), "artifacts")
ART = os.path.join(_ART_ROOT, "b3_ledger")
OUT = os.path.join(_ART_ROOT, "b3_prescan.json")
TIERS = [0.10, 0.25, 0.50, 0.75, 1.00]
VOID_FRAC = 0.30           # 预登记：全丢/全传帧数占比超过此值即作废


def load_frames():
    frames = {}
    for fn in sorted(os.listdir(ART)):
        if not fn.startswith("ledger_") or not fn.endswith(".csv"):
            continue
        rows = []
        with open(os.path.join(ART, fn), encoding="utf-8") as f:
            hdr = f.readline().strip().split(",")
            for line in f:
                v = line.rstrip("\n").split(",")
                d = dict(zip(hdr, v))
                rows.append({
                    "frame_id": d["frame_id"],
                    "src_idx": int(d["src_idx"]),
                    "src_type": d["src_type"],
                    "is_ego": int(d["is_ego"]),
                    "blk_r0": int(d["blk_r0"]),
                    "blk_c0": int(d["blk_c0"]),
                    "blk_hh": int(d["blk_hh"]),
                    "blk_ww": int(d["blk_ww"]),
                    "is_empty": int(d["is_empty"]),
                    "payload_bytes": int(d["payload_bytes"]),
                    "billed_bytes": int(d["billed_bytes"]),
                    "order_key": d["order_key"],
                    "sent": 0,
                    "arrived": 0,
                })
        frames[fn] = rows
    return frames


frames = load_frames()
print(f"载入 {len(frames)} 帧账本")
if not frames:
    raise SystemExit("没有账本，先跑 b3_ledger.py")

n_frames = len(frames)
void_thr = n_frames * VOID_FRAC
print(f"作废阈值：全丢或全传帧数 > {void_thr:.2f}（即 ≥{int(np.floor(void_thr))+1} 帧即作废）\n")

report = {"n_frames": n_frames, "void_frac": VOID_FRAC,
          "void_threshold_frames": round(void_thr, 3), "tiers": {}}

print(f"{'档位':>6} {'预算B':>10} {'实发B':>10} {'利用率':>8} {'全丢帧':>7} {'全传帧':>7} {'判定':>6}")
print("-" * 70)

for p in TIERS:
    n_drop_all = 0
    n_send_all = 0
    used_total = 0
    budget_total = 0
    per_frame = []
    all_rows = []

    for fn, rows in frames.items():
        rws = [dict(r) for r in rows]
        full = sum(r["billed_bytes"] for r in rws if not r["is_empty"] and not r["is_ego"])
        budget = int(np.floor(p * full))
        used = select_blocks(rws, budget)
        n_sent = sum(r["sent"] for r in rws)
        n_cand = sum(1 for r in rws if not r["is_empty"] and not r["is_ego"])

        if n_sent == 0:
            n_drop_all += 1
        if n_cand > 0 and n_sent == n_cand:
            n_send_all += 1

        used_total += used
        budget_total += budget
        per_frame.append({"frame": fn, "full_bytes": full, "budget_bytes": budget,
                          "sent_bytes": used, "n_sent": n_sent, "n_cand": n_cand,
                          "util": round(used / budget, 4) if budget > 0 else 0.0})
        all_rows.extend(rws)

    util = used_total / budget_total if budget_total > 0 else 0.0
    br = bias_report(all_rows)

    if abs(p - 1.00) < 1e-9:
        # 锚点：不参与全丢/全传判据，改为逐帧核验「全部候选块都发出」
        anchor_ok = all(f["n_sent"] == f["n_cand"] for f in per_frame)
        void = not anchor_ok
        verdict = "锚点通过" if anchor_ok else "锚点失败"
    else:
        void = (n_drop_all > void_thr) or (n_send_all > void_thr)
        verdict = "作废" if void else "通过"

    # 偏置 A：逐源「发送份额 vs 候选份额」对比（GPT 指定主口径）
    bias_cmp = {}
    for k, v in br["by_src"].items():
        bias_cmp[k] = {
            "sent_share": v["sent_share"],
            "cand_share": v["cand_share"],
            "diff": round(v["sent_share"] - v["cand_share"], 4),
        }

    report["tiers"][f"{p:.2f}"] = {
        "p": p,
        "budget_total": int(budget_total),
        "used_total": int(used_total),
        "utilization": round(util, 4),
        "n_drop_all_frames": n_drop_all,
        "n_send_all_frames": n_send_all,
        "void": bool(void),
        "verdict": verdict,
        "per_frame": per_frame,
        "bias_by_src": br["by_src"],
        "bias_by_group": br["by_group"],
        "bias_sent_vs_cand": bias_cmp,
    }
    print(f"{p:>6.2f} {budget_total:>10,} {used_total:>10,} "
          f"{util:>7.2%} {n_drop_all:>7} {n_send_all:>7} {verdict:>8}")

# 偏置 A：逐源「发送份额 vs 候选份额」
print("\n=== 偏置 A：逐源 发送份额 vs 候选份额（差为正=被高估）===")
for p in TIERS:
    t = report["tiers"][f"{p:.2f}"]
    items = sorted(t["bias_sent_vs_cand"].items(), key=lambda x: -abs(x[1]["diff"]))
    s = "  ".join(f"src{k}:{v['diff']:+.3f}" for k, v in items[:4])
    print(f"  p={p:.2f}: {s}")

# 偏置 B：按源类型汇总
print("\n=== 偏置 B：按源类型（发送块数 / 候选块数）===")
for p in TIERS:
    t = report["tiers"][f"{p:.2f}"]
    print(f"  p={p:.2f}: {t['bias_by_group']}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

valid = [p for p in TIERS if not report["tiers"][f"{p:.2f}"]["void"]]
print(f"\n通过的档位：{[f'{p:.2f}' for p in valid]}")
print(f"未通过的档位：{[f'{p:.2f}' for p in TIERS if report['tiers'][f'{p:.2f}']['void']]}")
print(f"\n已写 {OUT}")
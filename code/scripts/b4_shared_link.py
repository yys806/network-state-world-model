# -*- coding: utf-8 -*-
"""0.9.8 共享带宽模型（活跃源等分 + 空闲份额立即回收 + 源内 FIFO）。

按 GPT 2026-11-22 裁决（0.9.6 gpt_result.md）：
  - 同一竞争域每帧一个 20.8 Mbit/s 总速率池；
  - 有 k 个源存在「已就绪、未传完」的数据时，每个活跃源分得 20.8/k；
  - 源队列清空或新源变活跃时**立即重分**；
  - 分母不是该帧登记的源总数，而是**活跃**源数；
  - 源内按原有确定性顺序 FIFO，同时就绪用固定次序打破平局；
  - 包完整传完才记为到达；
  - 每帧独立计算名义完成时刻，允许超 100 ms；截止期只做 arrival<=D 过滤。

验收夹具（GPT 指定）：同帧两个源各 1 包，65,000 B 与 195,000 B，帧起点就绪
  → 预期完成时刻 50 ms 与 100 ms；第二包在 100 ms 边界仍可见。
这个夹具能区分「活跃源等分」与「静态均分」：
  静态均分下 195,000 B 那包要 150 ms 才完（不会被提前）。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_time_core import visible_set  # noqa: E402

RATE = 20.8e6
INF = float("inf")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "artifacts", "b4_shared_link.json")


def shared_timetable(pkts, rate_bps, frame_id=None):
    """活跃源等分带宽的离散事件排程。原地写 tx_start / arrival_time。

    pkts: 每项含 pkt_id / link_id(源) / frame_id / billed_bytes。
    返回 pkts。
    """
    # 按帧分批，每帧独立从 0 起算
    frames = {}
    for p in pkts:
        frames.setdefault(p.get("frame_id", ""), []).append(p)

    for _fid, group in frames.items():
        # 每源内部按稳定 pkt_id 排成 FIFO 队列
        by_src = {}
        for p in group:
            by_src.setdefault(p["link_id"], []).append(p)
        for s in by_src:
            by_src[s].sort(key=lambda p: p["pkt_id"])

        # 每源游标：当前包的剩余字节
        cursor = {s: 0 for s in by_src}
        remaining = {}
        for s, q in by_src.items():
            remaining[s] = float(q[0]["billed_bytes"]) if q else 0.0

        t = 0.0
        while True:
            active = [s for s in by_src if cursor[s] < len(by_src[s])]
            if not active:
                break
            k = len(active)
            per_rate = rate_bps / k            # bit/s
            # 到下一个事件（某源当前包传完）的时间
            dt = min(remaining[s] * 8.0 / per_rate for s in active)
            t += dt
            for s in active:
                remaining[s] -= per_rate * dt / 8.0
                if remaining[s] <= 1e-9:
                    p = by_src[s][cursor[s]]
                    p["tx_start"] = p.get("tx_start", 0.0)
                    p["arrival_time"] = t
                    cursor[s] += 1
                    if cursor[s] < len(by_src[s]):
                        remaining[s] = float(by_src[s][cursor[s]]["billed_bytes"])
                    else:
                        remaining[s] = 0.0
    return pkts


def static_timetable(pkts, rate_bps):
    """对照：静态均分（按该帧登记源数固定分之一，不回收空闲份额）。"""
    frames = {}
    for p in pkts:
        frames.setdefault(p.get("frame_id", ""), []).append(p)
    for _fid, group in frames.items():
        by_src = {}
        for p in group:
            by_src.setdefault(p["link_id"], []).append(p)
        n = len(by_src)
        per_rate = rate_bps / n
        for s, q in by_src.items():
            q.sort(key=lambda p: p["pkt_id"])
            clock = 0.0
            for p in q:
                dur = p["billed_bytes"] * 8.0 / per_rate
                p["tx_start"] = clock
                p["arrival_time"] = clock + dur
                clock += dur
    return pkts


res = {}

# ============ 夹具：活跃源等分 vs 静态均分 ============
print("=" * 72)
print("夹具：两源 65,000 B 与 195,000 B，帧起点就绪")
print("=" * 72)

fx = [
    {"pkt_id": "f0|sA|r000|c000", "frame_id": "f0", "link_id": "sA",
     "billed_bytes": 65_000},
    {"pkt_id": "f0|sB|r000|c000", "frame_id": "f0", "link_id": "sB",
     "billed_bytes": 195_000},
]
import copy
sh = shared_timetable(copy.deepcopy(fx), RATE)
st = static_timetable(copy.deepcopy(fx), RATE)

sh_arr = {p["pkt_id"]: round(p["arrival_time"] * 1000, 3) for p in sh}
st_arr = {p["pkt_id"]: round(p["arrival_time"] * 1000, 3) for p in st}
print("  活跃源等分:", sh_arr)
print("  静态均分  :", st_arr)

exp = {"f0|sA|r000|c000": 50.0, "f0|sB|r000|c000": 100.0}
ok_shared = all(abs(sh_arr[k] - v) < 1e-6 for k, v in exp.items())
differs = abs(st_arr["f0|sB|r000|c000"] - 100.0) > 1.0
print(f"  等分命中预期 50/100 ms: {ok_shared}")
print(f"  静态均分确实不同（{st_arr['f0|sB|r000|c000']} ms）: {differs}")

vis100 = visible_set(sh, 0.100)
ok_edge = "f0|sB|r000|c000" in vis100
print(f"  100 ms 边界第二包仍可见: {ok_edge}")
res["fixture"] = {"shared_ms": sh_arr, "static_ms": st_arr,
                  "expected_ms": exp, "shared_matches": bool(ok_shared),
                  "static_differs": bool(differs), "edge_visible": bool(ok_edge),
                  "pass": bool(ok_shared and differs and ok_edge)}

# ============ 累积性质：共享总字节 == 各包字节之和 ============
tot_bytes = sum(p["billed_bytes"] for p in sh)
last = max(p["arrival_time"] for p in sh)
implied = last * RATE / 8.0
print(f"\n  总字节 {tot_bytes:,} B；最后完成 {last*1000:.1f} ms；"
      f"该时刻累计可传 {implied:,.0f} B（应相等）")
res["conservation"] = {"total_bytes": tot_bytes, "last_arrival_ms": round(last * 1000, 3),
                       "capacity_at_last_ms": round(implied, 1),
                       "pass": bool(abs(implied - tot_bytes) < 1.0)}

# ============ 单调性：截止期放宽可见集只增 ============
print("\n=== 单调包含（共享模型）===")
ds = [0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.080, 0.100, 0.120, INF]
mono = True
cnt = []
for d in ds:
    v = visible_set(sh, d)
    cnt.append({"D": ("inf" if d == INF else int(d * 1000)), "n": len(v)})
    for d2 in ds:
        if d <= d2 and not v <= visible_set(sh, d2):
            mono = False
print("  可见包数:", cnt)
res["monotonic"] = {"counts": cnt, "pass": bool(mono)}

# ============ 确定性 ============
a1 = [p["arrival_time"] for p in sh]
a2 = [p["arrival_time"] for p in shared_timetable(copy.deepcopy(fx), RATE)]
res["deterministic"] = {"pass": bool(a1 == a2 and sh_arr == {
    p["pkt_id"]: round(p["arrival_time"] * 1000, 3)
    for p in shared_timetable(copy.deepcopy(fx), RATE)})}

print(f"\n汇总: 夹具={res['fixture']['pass']} 守恒={res['conservation']['pass']} "
      f"单调={mono} 确定性={res['deterministic']['pass']}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"已写 {OUT}")

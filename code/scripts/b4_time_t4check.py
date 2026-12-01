# -*- coding: utf-8 -*-
"""0.9.6 T4 补测：让「迟到包非空」，真正检验不回填与无跨帧积压。

前一版 T4 的 f1 只有 2 个 130,000 B 包，第二个恰好 = 100 ms，
迟到集合为空 → 测试退化成平凡情形。这里用 3 个包（第三个 150 ms）重做。

同时验证：同一档内 D1<=D2 时 visible(D1) 是 visible(D2) 的子集（单调包含）。
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_time_core import build_timetable, visible_set  # noqa: E402

RATE = 20.8e6
D = 0.100
INF = float("inf")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "artifacts", "b4_time_t4check.json")

res = {}

# ---------- T4 重做：f1 有真正的迟到包 ----------
f1 = [{"pkt_id": f"f1|s0|r{i}|c0", "frame_id": "f1", "link_id": "s0",
       "billed_bytes": 130_000} for i in range(3)]        # 50 / 100 / 150 ms
f2 = [{"pkt_id": f"f2|s0|r{i}|c0", "frame_id": "f2", "link_id": "s0",
       "billed_bytes": 130_000} for i in range(2)]
allp = copy.deepcopy(f1) + copy.deepcopy(f2)
build_timetable(allp, RATE)

arr1 = {p["pkt_id"]: round(p["arrival_time"] * 1000, 3)
        for p in allp if p["frame_id"] == "f1"}
arr2 = {p["pkt_id"]: round(p["arrival_time"] * 1000, 3)
        for p in allp if p["frame_id"] == "f2"}
print("f1 名义到达(ms):", arr1)
print("f2 名义到达(ms):", arr2)

vis1 = visible_set([p for p in allp if p["frame_id"] == "f1"], D)
late1 = {p["pkt_id"] for p in allp
         if p["frame_id"] == "f1" and p["arrival_time"] > D}
print(f"f1 可见 = {len(vis1)} 个；迟到 = {sorted(late1)}")

# 查 1：迟到包不进入「本帧有限截止期」与「后续帧任意截止期」的可见集
#   （D=+∞ 时本帧迟到包本就应可见 —— 那是 T2 的语义，不能算泄漏）
ok_no_backfill = True
vis_f1_at_D = visible_set([p for p in allp if p["frame_id"] == "f1"], D)
if late1 & vis_f1_at_D:
    ok_no_backfill = False
for d in [D, INF]:
    vis_f2 = visible_set([p for p in allp if p["frame_id"] == "f2"], d)
    if late1 & vis_f2:
        ok_no_backfill = False

# 查 2：把 f1 的迟到包整条移除后，f2 的名义时间表应完全不变（无跨帧积压）
trimmed = [p for p in copy.deepcopy(allp) if p["pkt_id"] not in late1]
build_timetable(trimmed, RATE)
arr2_trim = {p["pkt_id"]: round(p["arrival_time"] * 1000, 3)
             for p in trimmed if p["frame_id"] == "f2"}
ok_no_backlog = (arr2 == arr2_trim)

print(f"  查1 迟到包不进任何帧可见集: {ok_no_backfill}")
print(f"  查2 移除 f1 迟到包后 f2 时间表不变: {ok_no_backlog}  "
      f"({'一致' if ok_no_backlog else '变了: ' + str(arr2_trim)})")
res["T4_redo"] = {
    "f1_arrival_ms": arr1, "f2_arrival_ms": arr2,
    "late_in_f1": sorted(late1), "late_nonempty": len(late1) > 0,
    "no_backfill": bool(ok_no_backfill),
    "no_cross_frame_backlog": bool(ok_no_backlog),
    "pass": bool(ok_no_backfill and ok_no_backlog and len(late1) > 0)}

# ---------- 单调包含：D1<=D2 时 visible(D1) ⊆ visible(D2) ----------
print("\n=== 单调包含（GPT：按时块数随截止期放宽单调不减）===")
ds = [0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.080, 0.100]
mono = True
counts = []
for d in ds:
    v = visible_set(allp, d)
    counts.append({f"{d*1000:.0f}": len(v)})
    for d2 in ds:
        if d <= d2 and not v <= visible_set(allp, d2):
            mono = False
print("  各截止期可见包数:", counts)
print(f"  单调包含成立: {mono}")
res["monotonic_subset"] = {"counts": counts, "pass": bool(mono)}

# ---------- 边界：arrival == D 可见 / 略大不可见 ----------
edge = [{"pkt_id": "a", "link_id": "s", "billed_bytes": 130_000},
        {"pkt_id": "b", "link_id": "s", "billed_bytes": 130_000}]
build_timetable(edge, RATE)          # a=50ms, b=100ms
ok_eq = "b" in visible_set(edge, 0.100)
ok_gt = "b" not in visible_set(edge, 0.100 - 1e-9)
print(f"\n=== 边界 ===\n  恰等于 D 可见: {ok_eq}   略小于 D 不可见: {ok_gt}")
res["boundary"] = {"equal_visible": bool(ok_eq), "just_below_invisible": bool(ok_gt),
                   "pass": bool(ok_eq and ok_gt)}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print(f"\n汇总: T4重做={res['T4_redo']['pass']} 单调={mono} 边界={res['boundary']['pass']}")

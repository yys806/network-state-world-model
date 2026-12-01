# -*- coding: utf-8 -*-
"""PIJWM 1.0.0 规则层：模块 1 / 6 / 7 / 8 / 9（纯标准库，不依赖 torch）。

定位（研究者 2026-11-22 拍板，GPT+Gemini 核）：
  **整套流程除训练外跑通，不做精。** 本文件只做规则层，能秒级自测。

时间轴（取自 11.18 组会笔记，相对观测时刻）：
   0 ms   观测完成
  20 ms   载荷就绪（笔记里的 100→120）
  20–100  可传窗口，8 个 10 ms 子时隙（笔记里的 120→200）
 100 ms   上传截止
 140 ms   结果截止（笔记里的 240）

模块本版处理：
  1 观测装配  简化：时钟归一到相对毫秒；缺失显式标记（不填 0）
  2 双图      占位：不建图，用「源列表 + 链路容量矩阵」扁平表示
  6 服务实现  常数容量（本版不造假信道变化）；接口按 (slot, group, link) 预留
  7 交付账本  完整：分配落格、逐拍扣减、原子完成、续传、截止、终止原因
  8 效用项    代理：块内 L2 范数（已验证与真实价值同向）
  9 聚合      逐候选累加 → 期望 → 除以实际耗格；校准关闭
"""

SLOT_MS = 10.0
READY_MS = 20.0
DEADLINE_MS = 100.0
RESULT_MS = 140.0
N_SLOTS = 8

# 终止原因（模块 7，论文要列全）
TERM_OK = "按时交付"
TERM_TIMEOUT = "特征包未送达"        # 通信侧
TERM_NOT_READY = "载荷未就绪"        # 通信侧
TERM_NOT_SCHEDULED = "未获调度"      # 通信侧（预算不够，压根没开传）


def build_slots(n_groups=12, bits_per_cell=15_000):
    """模块 6：生成 (slot, group) 的容量表。

    本版容量为常数：不做距离/遮挡，理由是不伪造成信道变化；
    拐点机制来自「共享带宽 + 截止 + 出队顺序」，不依赖信道起伏。
    """
    slots = []
    for i in range(N_SLOTS):
        t0 = READY_MS + i * SLOT_MS
        cells = [{"slot": i, "t0": t0, "t1": t0 + SLOT_MS,
                  "group": g, "bits": bits_per_cell} for g in range(n_groups)]
        slots.append({"index": i, "t0": t0, "t1": t0 + SLOT_MS,
                      "capacity_bits": n_groups * bits_per_cell, "cells": cells})
    return slots


def shared_schedule(pkts, slots, order_key_fn):
    """模块 7 前置：活跃源等分带宽的逐拍排程。

    pkts: [{pkt_id, link_id, nbytes, order_key}]，仅含**获准开传**的包
    规则（GPT 2026-11-22 定）：
      - 每拍总容量由所有活跃源等分（分母是活跃源数，不是登记源数）
      - 源内按 order_key 严格 FIFO
      - 包完整传完才算到达（原子性）
    返回 pkts（原地写 arrival_ms / used_cells / term）
    """
    by_src = {}
    for p in pkts:
        by_src.setdefault(p["link_id"], []).append(p)
    for s in by_src:
        by_src[s].sort(key=order_key_fn)

    remaining = {}
    ptr = {s: 0 for s in by_src}
    for s, q in by_src.items():
        for p in q:                      # 全部先初始化，避免中途 KeyError
            p["arrival_ms"] = None
            p["used_cells"] = 0.0
            p["term"] = TERM_NOT_READY
        remaining[s] = q[0]["nbytes"] * 8.0

    bits_per_cell = slots[0]["cells"][0]["bits"]

    for slot in slots:
        active = [s for s in by_src if ptr[s] < len(by_src[s])]
        if not active:
            break
        k = len(active)
        cap_per_src = slot["capacity_bits"] / k
        for s in active:
            give = cap_per_src
            q = by_src[s]
            while give > 1e-9 and ptr[s] < len(q):
                take = min(give, remaining[s])
                give -= take
                remaining[s] -= take
                q[ptr[s]]["used_cells"] += take / bits_per_cell
                if remaining[s] > 1e-9:
                    break                     # 这一拍用完了，包还没传完
                # 原子完成
                q[ptr[s]]["arrival_ms"] = slot["t1"]
                q[ptr[s]]["term"] = (TERM_OK if slot["t1"] <= DEADLINE_MS
                                     else TERM_TIMEOUT)
                ptr[s] += 1
                remaining[s] = q[ptr[s]]["nbytes"] * 8.0 if ptr[s] < len(q) else 0.0

    # 收尾：没传完的记超时（资源耗尽在截止前未完成）
    for s, q in by_src.items():
        for p in q:
            if p["arrival_ms"] is None:
                p["term"] = TERM_TIMEOUT
    return pkts


def settle_ledger(all_pkts, scheduled_ids, slots, order_key_fn):
    """模块 7 完整账本：区分「未获调度」与「获调度但超时」。

    all_pkts: 本帧全部候选包
    scheduled_ids: 获准开传的包 ID 集合（预算装得下的那批）
    """
    cand = [dict(p) for p in all_pkts]
    to_sched = [p for p in cand if p["pkt_id"] in scheduled_ids]
    for p in cand:
        p.setdefault("arrival_ms", None)
        p.setdefault("used_cells", 0.0)
        if p["pkt_id"] not in scheduled_ids:
            p["term"] = TERM_NOT_SCHEDULED
    shared_schedule(to_sched, slots, order_key_fn)

    delivered = [p for p in cand if p["term"] == TERM_OK]
    return {
        "packets": cand,
        "delivered_ids": {p["pkt_id"] for p in delivered},
        "n_total": len(cand),
        "n_scheduled": len(to_sched),
        "n_delivered": len(delivered),
        "bytes_total": sum(p["nbytes"] for p in cand),
        "bytes_delivered": sum(p["nbytes"] for p in delivered),
        "cells_used": sum(p["used_cells"] for p in cand),
        "term_counts": _count_terms(cand),
    }


def _count_terms(pkts):
    out = {}
    for p in pkts:
        out[p["term"]] = out.get(p["term"], 0) + 1
    return out


def assemble_snapshot(src_meta, ledger_rows, t_ms=0.0):
    """模块 1 观测装配（简化）：时钟归一到相对毫秒 + 缺失显式标记。

    不做跨源身份重关联（用 dataset 已有的跨源共享 ID）。
    """
    snap = []
    for m in src_meta:
        missing = {k: (k not in m or m[k] is None)
                   for k in ("src_type", "agent_id", "is_ego")}
        snap.append({
            "src_idx": m.get("src_idx"),
            "src_type": m.get("src_type", ""),
            "is_ego": bool(m.get("is_ego", False)),
            "agent_id": m.get("agent_id", ""),
            "t_rel_ms": float(t_ms),
            "missing": missing,
        })
    arrived = {r["src_idx"] for r in ledger_rows if r.get("arrived") == 1}
    for s in snap:
        s["has_arrived_data"] = s["src_idx"] in arrived
    return snap


def value_proxy(l2_norm):
    """模块 8 代理：直接用块内 L2 范数当价值。

    这是**代理不是实现**：真实价值是「带已到手集合上下文的边际增量」，
    要离线逐包删除重跑检测才能标定。
    """
    return float(l2_norm)


def aggregate(candidates, lam_risk=0.0):
    """模块 9 聚合：逐候选 期望效用 / 期望耗格。校准本版关闭。

    candidates: [{name, per_future:[{delivered_values:[...], cells}]}]
    返回按分数降序的列表。
    """
    ranked = []
    for c in candidates:
        utils, cells = [], []
        for f in c["per_future"]:
            utils.append(sum(f["delivered_values"]))
            cells.append(f["cells"])
        mean_u = sum(utils) / len(utils) if utils else 0.0
        mean_c = sum(cells) / len(cells) if cells else 0.0
        score = (mean_u / mean_c) if mean_c > 0 else 0.0
        worst = sorted(utils)[max(0, int(len(utils) * 0.05) - 1)] if utils else 0.0
        ranked.append({"name": c["name"], "score": score,
                       "mean_utility": mean_u, "mean_cells": mean_c,
                       "worst5_utility": worst})
    ranked.sort(key=lambda x: (-x["score"], -x["worst5_utility"] * lam_risk))
    return ranked


# ---------------- 自测 ----------------
if __name__ == "__main__":
    ok = True

    def check(name, cond, extra=""):
        global ok
        print(f"  [{name}] {'PASS' if cond else 'FAIL'} {extra}")
        ok = ok and cond

    print("=== T1 容量表 ===")
    slots = build_slots(n_groups=12, bits_per_cell=15_000)
    check("8 拍", len(slots) == 8, f"实际 {len(slots)}")
    check("12 组", len(slots[0]["cells"]) == 12)
    check("每拍容量 180 kbit", slots[0]["capacity_bits"] == 180_000,
          f"实际 {slots[0]['capacity_bits']}")
    check("首拍 20–30 ms", slots[0]["t0"] == 20.0 and slots[0]["t1"] == 30.0)
    check("末拍 90–100 ms", slots[-1]["t0"] == 90.0 and slots[-1]["t1"] == 100.0)

    print("\n=== T2 单源单包按时 ===")
    pk = [{"pkt_id": "a", "link_id": "s0", "nbytes": 100_000, "order_key": 0}]
    shared_schedule(pk, slots, lambda p: p["order_key"])
    # 单源独占 180 kbit/拍 = 22,500 B/拍；100,000 B 需 4.44 拍 → 第 5 拍（70 ms）完成
    check("到达 70 ms", pk[0]["arrival_ms"] == 70.0, f"实际 {pk[0]['arrival_ms']}")
    check("判按时", pk[0]["term"] == TERM_OK, pk[0]["term"])

    print("\n=== T3 单源超载必超时 ===")
    big = [{"pkt_id": f"b{i}", "link_id": "s0", "nbytes": 100_000, "order_key": i}
           for i in range(5)]          # 500,000 B，8 拍只能传 180,000 B
    shared_schedule(big, slots, lambda p: p["order_key"])
    nd = sum(1 for p in big if p["term"] == TERM_OK)
    check("按时 < 5", nd < 5, f"按时 {nd}/5")

    print("\n=== T4 活跃源等分：两源时单源速度减半 ===")
    two = [{"pkt_id": "x", "link_id": "sA", "nbytes": 100_000, "order_key": 0},
           {"pkt_id": "y", "link_id": "sB", "nbytes": 100_000, "order_key": 0}]
    shared_schedule(two, slots, lambda p: p["order_key"])
    # 两源各 90 kbit/拍 = 11,250 B/拍；100,000/11,250 = 8.89 拍 → 传不完
    check("两源时都超时", all(p["term"] != TERM_OK for p in two),
          str([p["term"] for p in two]))

    print("\n=== T5 未获调度 vs 超时分开记 ===")
    allp = [{"pkt_id": "d1", "link_id": "s0", "nbytes": 10_000, "order_key": 0},
            {"pkt_id": "d2", "link_id": "s0", "nbytes": 10_000, "order_key": 1}]
    led = settle_ledger(allp, {"d1"}, slots, lambda p: p["order_key"])
    check("d1 交付", "d1" in led["delivered_ids"])
    check("d2 未获调度",
          led["term_counts"].get(TERM_NOT_SCHEDULED) == 1, str(led["term_counts"]))

    print("\n=== T6 模块 9 排序（按每格收益，不是总收益）===")
    cands = [
        # A：总共 4.8 效用、耗 10 格 → 0.48/格
        {"name": "A", "per_future": [{"delivered_values": [0.6] * 8, "cells": 10}]},
        # B：总共 2.4 效用、耗 3 格 → 0.80/格
        {"name": "B", "per_future": [{"delivered_values": [0.3] * 8, "cells": 3}]},
    ]
    rk = aggregate(cands)
    check("B 每格收益更高应排第一", rk[0]["name"] == "B",
          str([(r["name"], round(r["score"], 3)) for r in rk]))
    check("B 分数 = 0.8", abs(rk[0]["score"] - 0.8) < 1e-9, f"{rk[0]['score']}")
    check("A 分数 = 0.48", abs(rk[1]["score"] - 0.48) < 1e-9, f"{rk[1]['score']}")

    print("\n=== T7 模块 1 装配显式标记 ===")
    snap = assemble_snapshot(
        [{"src_idx": 0, "src_type": "vehicle", "is_ego": True, "agent_id": "v0"},
         {"src_idx": 1}],
        [{"src_idx": 0, "arrived": 1}])
    check("源数 2", len(snap) == 2)
    check("缺失被标记", snap[1]["missing"]["src_type"] is True, str(snap[1]["missing"]))
    check("ego 有数据", snap[0]["has_arrived_data"] is True)

    print(f"\n===== 总判定: {'全过' if ok else '有失败'} =====")

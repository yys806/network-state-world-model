# -*- coding: utf-8 -*-
"""0.9.6 时间轴核心逻辑（纯标准库，不依赖 torch / opencood）。

抽出来是为了能秒级跑纯逻辑验收，不用加载模型。
规则（GPT 批文）：
  - 名义到达 = 不设截止期时何时传完，不代表迟到包实际完成传输；
  - 给定 D 只交付 arrival_time <= D 的包，迟到不回填、不续传；
  - link_id 显式，链路内按稳定 pkt_id 串行，每帧重置链路时钟。
"""


def build_timetable(pkts, rate_bps):
    """原地写 tx_start / arrival_time。

    pkts 每项需含 pkt_id / frame_id / link_id / billed_bytes。
    分组键是 (frame_id, link_id) —— **每帧重置链路时钟**。
    只按 link_id 分组会让上一帧的包挤占下一帧链路时间，等价跨帧积压，
    已被 b4_time_t4check 查出，故必须带上 frame_id。
    """
    by_key = {}
    for p in pkts:
        by_key.setdefault((p.get("frame_id", ""), p["link_id"]), []).append(p)
    for _key, group in by_key.items():
        group.sort(key=lambda p: p["pkt_id"])
        clock = 0.0
        for p in group:
            dur = p["billed_bytes"] * 8.0 / rate_bps
            p["tx_start"] = clock
            p["arrival_time"] = clock + dur
            clock += dur
    return pkts


def visible_set(pkts, deadline):
    """给定截止期返回可见包 ID 集合。"""
    return {p["pkt_id"] for p in pkts if p["arrival_time"] <= deadline}

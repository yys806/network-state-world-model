# -*- coding: utf-8 -*-
"""用真实块大小跑账本：20 kB 下实际能到手几块"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json, sys, statistics
sys.path.insert(0, str(_repo / "code/artifacts/experiments/legacy-replay/code"))
from ledger_stub import Token, DeliveryLedger, ChannelStub

rows = json.load(open(str(_repo / "code/artifacts/legacy/scratch/qf_mv400.json")))["rows"]
# 取一帧的真实块字节：用 used_bytes / k 近似单块字节
fr = 400
sub = [r for r in rows if r["frame"] == fr]
print(f"帧 {fr}：{len(sub)} 个方案")
sizes = []
for r in sub:
    k = max(1, int(r["k"]))
    sizes.append(round(r["used_bytes"] / k))
sizes = sorted(set(sizes))
print("单块字节样本（去重）:", sizes[:12])

for cap in (25000, 12000):
    toks = [Token(tid=i, nbytes=sz) for i, sz in enumerate(sizes)]
    led = DeliveryLedger(toks, budget_bytes=20480, slots=8,
                         channel=ChannelStub(capacity_bits=cap, blocked_slots=[3, 6]))
    res = led.run(lambda slot, st: [t.tid for t in toks])
    print(f"容量 {cap//1000} kbit/槽：候选 {len(toks)} 块 → 到手 {len(res.delivered)} 块，"
          f"用字节 {res.used_bytes}，浪费 {res.wasted_bits} bit，守恒 {res.sent_bits == res.delivered_bits + res.wasted_bits}")

# -*- coding: utf-8 -*-
"""1.1.6 D2 验收：四条判据"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import random, sys
sys.path.insert(0, str(_repo / "code/artifacts/experiments/legacy-replay/code"))
from ledger_stub import Token, DeliveryLedger, ChannelStub

def mk_tokens(n=12, nbytes=2000):
    return [Token(tid=i, nbytes=nbytes, src=f"cav{i%3}", obs_ms=0) for i in range(n)]

print("=== 判据1：比特守恒（无遮挡，够传）===")
toks = mk_tokens(6, 1000)          # 6*1000*8 = 48000 bit
led = DeliveryLedger(toks, budget_bytes=20480, slots=8)
res = led.run(lambda slot, st: [t.tid for t in toks])
print(f"  发送 {res.sent_bits} = 到手 {res.delivered_bits} + 浪费 {res.wasted_bits}  -> {res.sent_bits == res.delivered_bits + res.wasted_bits}")
print(f"  到手 {len(res.delivered)}/6  用字节 {res.used_bytes} <= 20480 -> {res.used_bytes <= 20480}")

print("\n=== 判据2：预算封顶（token 总量远超预算）===")
toks = mk_tokens(30, 2000)          # 480000 bit 远大于 163840
led = DeliveryLedger(toks, budget_bytes=20480, slots=8)
res = led.run(lambda slot, st: [t.tid for t in toks])
print(f"  用字节 {res.used_bytes}  超预算? {res.used_bytes > 20480}")
print(f"  守恒 {res.sent_bits} = {res.delivered_bits} + {res.wasted_bits} -> {res.sent_bits == res.delivered_bits + res.wasted_bits}")

print("\n=== 判据3：原子性（传一半不算到手）===")
toks = [Token(tid=0, nbytes=20000)]   # 160000 bit，一帧 8 槽 × 25kbit=200kbit 够，但预算只给 8 kB
led = DeliveryLedger(toks, budget_bytes=8000, slots=8)
res = led.run(lambda slot, st: [0])
print(f"  发送 {res.sent_bits} / 需要 {toks[0].bits}，到手? {res.delivered}，半截? {res.partial}")
print(f"  判定：{'通过（未完成不计到手）' if res.delivered == [] else '失败'}")

print("\n=== 判据4：遮挡与随机策略 ===")
random.seed(0)
toks = mk_tokens(20, 1500)
led = DeliveryLedger(toks, budget_bytes=20480, slots=8,
                     channel=ChannelStub(capacity_bits=25000, blocked_slots=[2, 5]))
def rand_policy(slot, st):
    order = [t.tid for t in toks if t.tid not in st["delivered"]]
    random.shuffle(order)
    return order
res = led.run(rand_policy)
print(f"  到手 {len(res.delivered)}/20，用字节 {res.used_bytes}，浪费 {res.wasted_bits} bit")
print("  逐槽：", [(s["slot"], s["capacity"], s["used"]) for s in res.per_slot])
print(f"  守恒 {res.sent_bits == res.delivered_bits + res.wasted_bits}")

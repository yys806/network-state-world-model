# -*- coding: utf-8 -*-
"""1.1.6 D2：交付账本 + 信道桩

职责边界：
  - 只负责「传了之后到底到手什么」，不负责挑块、不负责算检测质量。
  - 规则可复现（无随机，除非显式给 SNR 序列）。

核心不变量：
  发送比特 == 到手比特 + 浪费比特
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class Token:
    tid: int
    nbytes: int
    src: str = ""
    obs_ms: int = 0
    sent_bits: int = 0          # 已发出去的比特
    done: bool = False          # 是否完整到手

    @property
    def bits(self) -> int:
        return self.nbytes * 8

    @property
    def remaining(self) -> int:
        return max(0, self.bits - self.sent_bits)


class ChannelStub:
    """按 SNR 查表给每子时隙可用比特；遮挡给 0。

    ⚠️ 容量表是本任务自定的桩参数，不是课题定稿口径。
    """

    TABLE = [(-10.0, 0), (0.0, 2000), (10.0, 8000), (16.6, 20000), (30.0, 25000)]

    def __init__(self, capacity_bits: int = 25000, blocked_slots: Sequence[int] = ()):
        self.capacity_bits = capacity_bits
        self.blocked = set(blocked_slots)

    def capacity(self, slot: int, snr_db: Optional[float] = None) -> int:
        if slot in self.blocked:
            return 0
        if snr_db is None:
            return self.capacity_bits
        cap = 0
        for th, bits in self.TABLE:
            if snr_db >= th:
                cap = bits
        return min(cap, self.capacity_bits)


@dataclass
class DeliveryResult:
    delivered: List[int]
    partial: List[int]
    sent_bits: int
    delivered_bits: int
    wasted_bits: int
    used_bytes: int
    per_slot: List[Dict]


class DeliveryLedger:
    """逐子时隙推进的交付账本。

    用法：
        led = DeliveryLedger(tokens, budget_bytes=20480, slots=8, slot_ms=10)
        res = led.run(lambda slot, state: [tid1, tid2])   # 策略返回本子时隙想传的 token
    """

    def __init__(self, tokens: Sequence[Token], budget_bytes: int = 20480,
                 slots: int = 8, slot_ms: int = 10, channel: Optional[ChannelStub] = None,
                 require_fit: bool = False):
        self.tokens: Dict[int, Token] = {t.tid: t for t in tokens}
        self.budget_bytes = budget_bytes
        self.slots = slots
        self.slot_ms = slot_ms
        self.channel = channel or ChannelStub()
        self.require_fit = require_fit   # 默认 False：账本只记录，不做调度决策（调度归策略/决策器）
        self.used_bits = 0

    # ---------- 对外只读状态 ----------
    @property
    def delivered(self) -> List[int]:
        return [t.tid for t in self.tokens.values() if t.done]

    def state(self, slot: int) -> Dict:
        return {
            "slot": slot,
            "delivered": self.delivered,
            "remaining_budget_bits": self.budget_bytes * 8 - self.used_bits,
        }

    # ---------- 主循环 ----------
    def run(self, policy, snr_seq: Optional[Sequence[Optional[float]]] = None) -> DeliveryResult:
        per_slot = []
        for slot in range(self.slots):
            want = list(policy(slot, self.state(slot)) or [])
            cap = self.channel.capacity(slot, None if snr_seq is None else snr_seq[slot])
            cap = min(cap, self.budget_bytes * 8 - self.used_bits)   # 预算也是上限
            used = 0
            took = []
            for tid in want:
                t = self.tokens.get(tid)
                if t is None or t.done or t.remaining == 0:
                    continue
                if used >= cap:
                    break
                if self.require_fit and t.remaining > cap - used:
                    continue          # 本槽装不下就跳过，留给后面能装完的
                send = min(t.remaining, cap - used)
                t.sent_bits += send
                used += send
                took.append((tid, send))
                if t.remaining == 0:
                    t.done = True
            self.used_bits += used
            per_slot.append({"slot": slot, "capacity": cap, "used": used, "tokens": took})

        sent = sum(t.sent_bits for t in self.tokens.values())
        delivered_bits = sum(t.bits for t in self.tokens.values() if t.done)
        wasted = sent - delivered_bits
        assert wasted >= 0, f"浪费为负：sent={sent} delivered={delivered_bits}"
        assert self.used_bits <= self.budget_bytes * 8, "超预算"
        return DeliveryResult(
            delivered=[t.tid for t in self.tokens.values() if t.done],
            partial=[t.tid for t in self.tokens.values() if (not t.done) and t.sent_bits > 0],
            sent_bits=sent,
            delivered_bits=delivered_bits,
            wasted_bits=wasted,
            used_bytes=(self.used_bits + 7) // 8,
            per_slot=per_slot,
        )

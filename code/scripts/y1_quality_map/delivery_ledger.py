"""PIJWM 2.4.1. Frame-order delivery on an abstract clock.

step() reports bits at the frame deadline. late_ids identifies blocks whose
last fragment will arrive later, so a late block can have a partial prefix
at the deadline. settled gives the same cohort's counters after draining.
Only fresh, complete deliveries populate the next frame's cache.

Actions are ordered lists of Token.id values. Earlier frames reserve shared
capacity first, then action order breaks ties. No retries or carry-over.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from math import ceil
from random import Random


def _clock(value):
    # Use decimal coordinates, avoiding repeated additions of rounded L/8.
    return Fraction(str(value))


def _number(value):
    return int(value) if value.denominator == 1 else float(value)


@dataclass(frozen=True)
class Token:
    sequence: str | int
    source_id: str | int
    observation: int | float | str
    spatial_id: int | str | tuple
    codec: str
    n_bytes: int
    integrity_ok: bool = True

    def __post_init__(self):
        if type(self.n_bytes) is not int or self.n_bytes <= 0:
            raise ValueError("n_bytes must be a positive integer")

    @property
    def id(self):
        return (self.sequence, self.source_id, self.observation, self.spatial_id, self.codec)

    @property
    def bits(self):
        return 8 * self.n_bytes

    @property
    def cache_key(self):
        return (self.sequence, self.source_id, self.spatial_id, self.codec)


class ServiceProcess:
    """Sample every RB, including idle ones, independently of the action."""

    def __init__(self, cfg):
        self.M = cfg.get("M", 1)
        self.c = cfg.get("c", 40_000)
        self.p = cfg.get("p", 0)
        self.mode = cfg.get("mode", "indep")
        self.delay = cfg.get("delay_slots", 0)
        if type(self.M) is not int or self.M not in (1, 2, 3, 4):
            raise ValueError("M must be 1..4")
        if type(self.c) is not int or self.c < 0:
            raise ValueError("c must be a nonnegative integer")
        if self.p not in (0, 0.01, 0.05) or self.delay not in (0, 1):
            raise ValueError("invalid erasure probability or delay")
        if self.mode not in ("indep", "common", "burst"):
            raise ValueError("invalid correlation mode")
        self._burst_frame = None

    def sample(self, rng, frame_idx, slot_idx):
        if self.mode == "indep":
            erased = [bool(rng.random() < self.p) for _ in range(self.M)]
        elif self.mode == "common":
            erased = [bool(rng.random() < self.p)] * self.M
        else:
            if self._burst_frame != frame_idx:
                self._burst_frame = frame_idx
                self._burst = bool(rng.random() < self.p)
            erased = [self._burst] * self.M
        return dict(slot=slot_idx, capacity_bits=[self.c] * self.M, erased=erased)


COUNTERS = ("sent_bits", "recv_bits", "lost_bits", "inflight_bits",
            "useful_bits", "partial_bits", "expired_bits", "wasted_bits")


@dataclass
class StepResult:
    t_obs: int | float
    t_ready: int | float
    D: int | float
    W: int | float
    budget_bits: int
    service_bits: int = 0
    sent_bits: int = 0
    recv_bits: int = 0
    lost_bits: int = 0
    inflight_bits: int = 0
    useful_bits: int = 0
    partial_bits: int = 0
    expired_bits: int = 0
    wasted_bits: int = 0
    on_time_ids: list = field(default_factory=list)
    partial_ids: list = field(default_factory=list)
    lost_ids: list = field(default_factory=list)
    late_ids: list = field(default_factory=list)
    ego_ids: list = field(default_factory=list)
    cache_used: dict = field(default_factory=dict)
    per_slot: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    settled: dict = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data["cache_used"] = [dict(id=k, age=v) for k, v in self.cache_used.items()]
        return data


def _classify(token, sent, fragments, deadline):
    # Monotone offsets and no retries make received ranges disjoint.
    recv = lost = inflight = end = 0
    contiguous = True
    arrival = None
    for f in fragments:
        n = f["bits"]
        if f["erased"]:
            lost += n
            continue
        contiguous &= f["offset"] == end
        end = f["offset"] + n
        arrival = f["arrival"]
        if arrival <= deadline:
            recv += n
        else:
            inflight += n

    complete = contiguous and end == token.bits
    valid = complete and token.integrity_ok
    on_time = valid and recv == token.bits and arrival <= deadline
    partial = 0 < recv < token.bits
    late = valid and arrival > deadline
    block = dict(id=token.id, bits=token.bits, integrity_ok=token.integrity_ok,
                 t_arr=_number(arrival) if complete else None, on_time=on_time,
                 sent_bits=sent, recv_bits=recv, lost_bits=lost, inflight_bits=inflight,
                 useful_bits=recv if on_time else 0, partial_bits=recv if partial else 0,
                 expired_bits=recv if not (on_time or partial) else 0,
                 wasted_bits=0 if on_time else sent)
    return block, late


class DeliveryLedger:
    """Supply one frame initially, then pass tokens= on subsequent steps.

    observation defaults to the clock coordinate unless t_obs is supplied.
    frame_period bounds cache age and defaults to L. Ego is always local.
    service_enabled=False models a zero-service frame on the same clock.
    """

    def __init__(self, tokens, budget_bytes, M=1, c=40_000, p=0, delay_slots=0,
                 mode="indep", enc_delay=0, slots=8, *, L, seed=0,
                 frame_period=None, ego_source_id="ego"):
        if type(budget_bytes) is not int or budget_bytes not in (20_000, 40_000, 60_000, 120_000):
            raise AssertionError("budget_bytes must be 20000, 40000, 60000 or 120000")
        self.budget_bits = 8 * budget_bytes
        self.L = _clock(L)
        self.period = self.L if frame_period is None else _clock(frame_period)
        self.enc_delay = _clock(enc_delay)
        if slots != 8 or self.L <= 0 or self.period <= 0 or self.enc_delay < 0:
            raise ValueError("require eight slots, positive L and period, nonnegative enc_delay")
        self.width = self.L / 8
        self.service = ServiceProcess(dict(M=M, c=c, p=p, mode=mode, delay_slots=delay_slots))
        self.rng = Random(seed)
        self.ego = ego_source_id
        self.tokens = list(tokens)
        self.index = 0
        self.previous = None
        self.cache = {}
        self.active = deque()

    def _schedule(self, selected, result, t_obs, t_ready, enabled):
        service = self.service
        sent = {t.id: 0 for t in selected}
        fragments = {t.id: [] for t in selected}
        queue = deque(selected)
        remaining = self.budget_bits
        self.events = {t: mask for t, mask in self.events.items() if t >= t_obs}

        # Absolute integer bit positions on each RB share capacity even if
        # window starts are offset by a nonintegral number of slots.
        def tick(time):
            return (time - self.origin) * service.c // self.width

        # A bit must fit entirely after the encoder is ready.
        ready_tick = tick(t_obs) + ceil((t_ready - t_obs) * service.c / self.width)
        for i in range(8):
            start = t_obs + i * self.width
            stop = start + self.width
            arrival = stop + service.delay * self.width
            # Aligned overlapping slots share the same RB events. Burst is
            # explicitly tied to the observation frame, not the slot.
            if start in self.events:
                slot = dict(slot=i, capacity_bits=[service.c] * service.M,
                            erased=list(self.events[start]))
            else:
                slot = service.sample(self.rng, self.index, i)
                if service.mode != "burst":
                    self.events[start] = tuple(slot["erased"])
            slot.update(start=_number(start), stop=_number(stop), fragments=[], available_bits=[])
            result.per_slot.append(slot)
            for rb, erased in enumerate(slot["erased"]):
                cursor = max(tick(start), ready_tick, self.cursor[rb])
                available = max(0, tick(stop) - cursor) if enabled else 0
                slot["available_bits"].append(available)
                result.service_bits += available
                while queue and available and remaining:
                    token = queue[0]
                    key = token.id
                    n = min(token.bits - sent[key], available, remaining)
                    fragment = dict(id=key, rb=rb, offset=sent[key], bits=n,
                                    erased=erased, arrival=None if erased else arrival)
                    fragments[key].append(fragment)
                    slot["fragments"].append(fragment)
                    sent[key] += n
                    remaining -= n
                    available -= n
                    cursor += n
                    self.cursor[rb] = cursor
                    if sent[key] == token.bits:
                        queue.popleft()
        return sent, fragments

    def step(self, action, *, tokens=None, t_obs=None, sequence=None, service_enabled=True):
        frame = self.tokens if tokens is None else list(tokens)
        if frame:
            if sequence is None:
                sequence = frame[0].sequence
            if t_obs is None:
                t_obs = frame[0].observation
            if any(t.sequence != sequence or t.observation != frame[0].observation for t in frame):
                raise ValueError("one observation and sequence per frame")
        if sequence is None or t_obs is None:
            raise ValueError("empty frames need sequence and t_obs")
        by_id = {t.id: t for t in frame}
        ids = list(action)
        if len(by_id) != len(frame) or len(set(ids)) != len(ids):
            raise ValueError("duplicate block id")
        selected = [by_id[k] for k in ids if by_id[k].source_id != self.ego]
        t_obs = _clock(t_obs)
        t_ready = t_obs + self.enc_delay
        D = t_obs + self.L
        result = StepResult(*map(_number, (t_obs, t_ready, D, max(0, D - t_ready))),
                            budget_bits=self.budget_bits)
        result.ego_ids = [t.id for t in frame if t.source_id == self.ego]
        if self.previous is None or sequence != self.sequence:
            self.origin = t_obs
            self.cursor = [0] * self.service.M
            self.events = {}
            self.cache.clear()
            self.active.clear()
        elif t_obs <= self.previous:
            raise ValueError("observation times must increase within a sequence")
        elif t_obs - self.previous > self.period:
            self.cache.clear()
        self.sequence = sequence
        self.previous = t_obs
        self.tokens = frame
        sent, fragments = self._schedule(selected, result, t_obs, t_ready, service_enabled)
        fresh = {}
        settled = dict.fromkeys(COUNTERS, 0)
        for t in selected:
            block, late = _classify(t, sent[t.id], fragments[t.id], D)
            result.blocks.append(block)
            for name in COUNTERS:
                setattr(result, name, getattr(result, name) + block[name])
                settled[name] += block[name]
            if block["on_time"]:
                result.on_time_ids.append(t.id)
                fresh[t.cache_key] = (t.id, fragments[t.id][-1]["arrival"])
            if block["lost_bits"]:
                result.lost_ids.append(t.id)
            if block["partial_bits"]:
                result.partial_ids.append(t.id)
            if late:
                result.late_ids.append(t.id)
            # Move post-deadline arrivals out of flight. A complete late
            # block's prefix now belongs to the same expired block.
            settled["recv_bits"] += block["inflight_bits"]
            settled["inflight_bits"] -= block["inflight_bits"]
            if block["recv_bits"] + block["inflight_bits"] == t.bits:
                settled["partial_bits"] -= block["partial_bits"]
                settled["expired_bits"] += block["partial_bits"] + block["inflight_bits"]
            else:
                settled["partial_bits"] += block["inflight_bits"]
        result.settled = settled
        for t in frame:
            key = t.cache_key
            if key not in fresh and key in self.cache:
                result.cache_used[self.cache[key][0]] = 1
        self.cache = fresh
        while self.active and self.active[0][0] + self.width <= t_obs:
            self.active.popleft()
        history = []
        for slot in result.per_slot:
            stop = t_obs + (slot["slot"] + 1) * self.width
            history.append((stop, [f.copy() for f in slot["fragments"]]))
            for f in slot["fragments"]:
                if not f["erased"]:
                    f["arrival"] = _number(f["arrival"])
        self.active.append((D, selected, history))
        self.index += 1
        return result

    def state(self, *, t_obs=None, sequence=None):
        """Snapshot at the last deadline or at the next policy's decision time."""
        state = dict(queue=[], inflight=[], cache=[])
        if self.previous is None or (sequence is not None and sequence != self.sequence):
            return state
        now = self.previous + self.L if t_obs is None else _clock(t_obs)
        if t_obs is None or now - self.previous <= self.period:
            state["cache"] = [key for key, arrival in self.cache.values() if arrival <= now]
        for deadline, selected, slots in self.active:
            pending = {t.id: t.bits for t in selected}
            for stop, fragments in slots:
                if stop > now:
                    break
                for f in fragments:
                    pending[f["id"]] -= f["bits"]
                    if not f["erased"] and f["arrival"] > now:
                        state["inflight"].append(dict(f, arrival=_number(f["arrival"])))
            if now < deadline:
                state["queue"].extend(dict(id=k, bits=v) for k, v in pending.items() if v)
        return state


def replay(frames, policy, cfg, seed):
    """Frames are token lists or dicts with tokens and optional step keywords.
    policy(tokens, state) returns ordered ids and sees no future outcomes.
    Totals sum per-frame deadline snapshots, with drained counts separately.
    """
    ledger = DeliveryLedger([], **cfg, seed=seed)
    rows = []
    for frame in frames:
        args = dict(frame) if isinstance(frame, dict) else {"tokens": frame}
        tokens = list(args.pop("tokens"))
        obs = args.get("t_obs", tokens[0].observation if tokens else None)
        seq = args.get("sequence", tokens[0].sequence if tokens else None)
        action = policy(tuple(tokens), ledger.state(t_obs=obs, sequence=seq))
        result = ledger.step(action, tokens=tokens, **args)
        rows.append(result.to_dict())
    totals = {k: sum(row[k] for row in rows) for k in (*COUNTERS, "budget_bits", "service_bits")}
    settled = {k: sum(row["settled"][k] for row in rows) for k in COUNTERS}
    return dict(frames=rows, totals=totals, settled=settled)

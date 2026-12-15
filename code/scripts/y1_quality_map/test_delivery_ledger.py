"""Run directly to verify the PIJWM 2.4.1 delivery ledger on CPU."""
import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from delivery_ledger import DeliveryLedger, Token, replay
from run_paths import checked_output


def token(obs=0, size=8, pos=0, src="A", seq="s"):
    return Token(seq, src, obs, pos, "z", size)


def all_ids(tokens, state=None):
    return [t.id for t in tokens]


def run_frame(tokens, **kwargs):
    ledger = DeliveryLedger(tokens, 20_000, L=8, **kwargs)
    return ledger.step(all_ids(tokens))


def exercise():
    # Boundary inputs, not measured data. Nonintegral clock, half a slot
    # spent encoding, exactly 4,000 bits left in the budget for the last slot.
    frames = []
    for i in range(32):
        frame = [token(8 * i / 10, n, j) for j, n in enumerate((5000, 3400, 2500, 9100, 11))]
        if i % 4 == 0:
            frame[0] = replace(frame[0], integrity_ok=False)
        frames.append(frame)
    cfg = dict(budget_bytes=20_000, M=3, c=8000, p=0.05, delay_slots=1,
               L=0.8, enc_delay=0.05)
    runs = {mode: replay(frames, all_ids, dict(cfg, mode=mode), seed=1)
            for mode in ("indep", "common", "burst")}
    return frames, runs


def audit(frames, runs):
    """Rebuild counts from RB events and input lengths, independently of blocks."""
    errors = Counter()
    for mode, run in runs.items():
        totals = Counter()
        drained = Counter()
        for tokens, row in zip(frames, run["frames"], strict=True):
            lengths = {t.id: t.n_bytes * 8 for t in tokens}
            tx, rx, lost, flying = (Counter() for _ in range(4))
            slots = row["per_slot"]
            assert len(slots) == 8
            for i, slot in enumerate(slots):
                mask = slot["erased"]
                if mode != "indep":
                    assert len(set(mask)) == 1
                if mode == "burst":
                    assert mask == slots[0]["erased"]
                used = [0, 0, 0]
                for f in slot["fragments"]:
                    k, n, rb = f["id"], f["bits"], f["rb"]
                    assert 0 < n <= lengths[k] - tx[k] and f["offset"] == tx[k]
                    assert f["erased"] == mask[rb]
                    used[rb] += n
                    tx[k] += n
                    if mask[rb]:
                        lost[k] += n
                    elif i == 7:  # d=1, only the final slot misses D
                        flying[k] += n
                    else:
                        rx[k] += n
                assert max(used) <= (4000 if i == 0 else 8000)

            for final, actual, aggregate in ((False, row, totals), (True, row["settled"], drained)):
                received = rx + flying if final else rx
                useful = partial = expired = 0
                for t in tokens:
                    n = received[t.id]
                    if n < lengths[t.id]:
                        partial += n
                    elif t.integrity_ok and not flying[t.id]:
                        useful += n
                    else:
                        expired += n
                first = dict(sent_bits=sum(tx.values()), recv_bits=sum(received.values()),
                             lost_bits=sum(lost.values()), inflight_bits=0 if final else sum(flying.values()))
                second = dict(useful_bits=useful, partial_bits=partial, expired_bits=expired,
                              wasted_bits=sum(tx.values()) - useful)
                errors["transport"] += any(actual[k] != v for k, v in first.items())
                errors["classification"] += any(actual[k] != v for k, v in second.items())
                aggregate.update(first)
                aggregate.update(second)
            capacity = 3 * (4000 + 7 * 8000)
            errors["limits"] += (row["budget_bits"] != 160_000 or row["service_bits"] != capacity
                                 or sum(tx.values()) > min(160_000, capacity))
        for expected, actual in ((totals, run["totals"]), (drained, run["settled"])):
            assert all(actual[k] == v for k, v in expected.items())
    return dict(errors)


def conservation(check, runs):
    rows = [r for run in runs.values() for r in run["frames"]]
    views = rows + [r["settled"] for r in rows]
    assert all(any(r[k] > 0 for r in rows) for k in
               ("lost_bits", "inflight_bits", "partial_bits", "useful_bits", "expired_bits"))
    assert all(type(v) is int for r in views for k, v in r.items() if k.endswith("_bits"))
    check("P1.1 sent = recv + lost + inflight", 0,
          max(abs(r["sent_bits"] - r["recv_bits"] - r["lost_bits"] - r["inflight_bits"])
              for r in views))
    check("P1.2 recv = useful + partial + expired", 0,
          max(abs(r["recv_bits"] - r["useful_bits"] - r["partial_bits"] - r["expired_bits"])
              for r in views))
    limited = run_frame([token(size=100)], c=9)
    check("P1.3 budget and service bounds", [0, 160_000, 72],
          [max(max(0, r["sent_bits"] - min(r["budget_bits"], r["service_bits"]))
               for r in rows + [limited.to_dict()]),
           max(r["sent_bits"] for r in rows), limited.sent_bits])

    a, b = token(), token(8)
    ledger = DeliveryLedger([a], 20_000, L=8, c=8)
    first = ledger.step([a.id])
    second = ledger.step([b.id], tokens=[b], service_enabled=False)
    check("P1.4 cached bits excluded from reception", [64, 0, 0, {a.id: 1}],
          [first.recv_bits, second.recv_bits, second.sent_bits, second.cache_used])


def boundaries(check):
    blocks = [token(size=5000, pos=j, src=src) for src in ("A", "B") for j in (0, 74)]
    ideal = run_frame(blocks, M=4, c=4_000_000, p=0, delay_slots=0)
    check("P2.1 ideal service", [all_ids(blocks), [40_000] * 4, 0],
          [ideal.on_time_ids, [b["recv_bits"] for b in ideal.blocks], ideal.wasted_bits])

    ego = token(src="ego")
    empty = run_frame([ego, token()], c=0)
    check("P2.2 zero service, empty cache", [[], [ego.id], 0, 0, {}],
          [empty.on_time_ids, empty.ego_ids, empty.sent_bits, empty.recv_bits, empty.cache_used])

    old = [token(), token(src="B"), token(pos=1), token(size=9, pos=2)]
    ledger = DeliveryLedger(old, 20_000, L=8, c=25)
    previous = ledger.step(all_ids(old))
    current = [token(8), token(8, pos=2), token(8, src="C"), replace(token(8, pos=1), codec="x")]
    outage = ledger.step(all_ids(current), tokens=current, service_enabled=False)
    stale = ledger.step([], tokens=[token(16)])
    ledger.step([token(24).id], tokens=[token(24)])
    gap = ledger.step([], tokens=[token(33)])
    ledger.step([token(41).id], tokens=[token(41)])
    reset = ledger.step([], tokens=[token(seq="new")])
    check("P2.3 only matching complete history, age one",
          [[old[-1].id], [], {old[0].id: 1}, {}, {}, {}],
          [previous.partial_ids, outage.on_time_ids, outage.cache_used,
           stale.cache_used, gap.cache_used, reset.cache_used])

    a = token()
    exact = run_frame([a], c=8)
    check("P2.4 arrival at D", [8, 8, [a.id]],
          [exact.D, exact.blocks[0]["t_arr"], exact.on_time_ids])

    # Exercise both the one-bit deficit and increasing a fitting size by one byte.
    short = run_frame([token(size=2)], c=15, enc_delay=7)
    larger = run_frame([replace(a, n_bytes=a.n_bytes + 1)], c=8)
    check("P2.5 one bit short and one extra byte",
          [[1, [a.id], [], 15, 15], [8, [a.id], [], 64, 64]],
          [[r.blocks[0]["bits"] - r.recv_bits, r.partial_ids, r.on_time_ids,
            r.wasted_bits, r.sent_bits] for r in (short, larger)])

    ledger = DeliveryLedger([a], 20_000, L=8, c=8, delay_slots=1)
    late = ledger.step([a.id])
    state = ledger.state()
    check("P2.6 sent in full, late completion", [64, 56, 8, 9, [a.id], [], 64, 8, []],
          [late.sent_bits, late.recv_bits, late.inflight_bits, late.blocks[0]["t_arr"],
           late.late_ids, late.on_time_ids, late.settled["expired_bits"],
           sum(f["bits"] for f in state["inflight"]), state["cache"]])

    first, second = token(size=18), token(4, size=32)
    ledger = DeliveryLedger([first], 20_000, L=8, c=16, M=2, p=0.05, seed=1)
    left = ledger.step([first.id])
    visible = ledger.state(t_obs=4)
    right = ledger.step([second.id], tokens=[second])
    overlap = []
    for i in range(4):
        pair = (left.per_slot[4+i], right.per_slot[i])
        overlap.append([sum(f["bits"] for s in pair for f in s["fragments"] if f["rb"] == rb)
                        for rb in range(2)])
    shared = all(a["erased"] == b["erased"] for a, b in zip(left.per_slot[4:], right.per_slot[:4]))
    # Seed 1 erases RB draws 9 and 13 in the overlap, then 19 and 20
    # outside it (zero-based). Each costs the second frame 16 bits.
    overlap_lost = sum(f["bits"] for slot in right.per_slot[:4]
                       for f in slot["fragments"] if f["erased"])
    full, shifted = token(size=32), token(4.5, size=32)
    ledger = DeliveryLedger([full], 20_000, L=8, c=16, M=2)
    before = ledger.step([full.id])
    after = ledger.step([shifted.id], tokens=[shifted])
    check("P2.7 overlapping windows share each RB",
          [[[16, 16]] * 4, 144, 240, True, 32, 64, [], [16], 256, 144],
          [overlap, left.sent_bits, right.sent_bits, shared, overlap_lost, right.lost_bits,
           visible["cache"], [b["bits"] for b in visible["queue"]], before.sent_bits, after.sent_bits])

    choices = [token(size=16), token(size=16, src="B")]
    traces, outcomes = [], []
    for order in (choices, choices[::-1]):
        ledger = DeliveryLedger(choices, 20_000, L=8, c=16, M=2, p=0.05, seed=1)
        r = ledger.step(all_ids(order))
        traces.append([s["erased"] for s in r.per_slot])
        outcomes.append([r.on_time_ids, ledger.state()["cache"], r.partial_ids, r.wasted_bits])
    x, y = all_ids(choices)
    check("P2.8 same erasures, swapped action order", [True, True, [[[x], [x], [y], 128],
                                                               [[y], [y], [x], 128]]],
          [traces[0] == traces[1], any(map(any, traces[0])), outcomes])


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = checked_output(args.out) if args.out else None
    cases = []

    def check(name, expected, got):
        def report(value):
            if isinstance(value, dict) and any(isinstance(k, tuple) for k in value):
                return [dict(id=k, age=v) for k, v in value.items()]
            if isinstance(value, list):
                return [report(v) for v in value]
            return value
        cases.append({"case": name, "expected": report(expected), "got": report(got),
                      "pass": got == expected})

    frames, runs = exercise()
    conservation(check, runs)
    boundaries(check)
    first, second = encoded(runs), encoded(exercise()[1])
    check("P6.1 identical replay bytes", [hashlib.sha256(first).hexdigest(), True],
          [hashlib.sha256(second).hexdigest(), first == second])
    check("P6.2 independent reconstruction, mismatched counts",
          dict(transport=0, classification=0, limits=0), audit(frames, runs))
    failures = [c["case"] for c in cases if not c["pass"]]
    summary = dict(n_pass=len(cases) - len(failures), n_fail=len(failures))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(cases=cases, summary=summary), indent=2, allow_nan=False)
                          + "\n", encoding="utf-8")
    print(json.dumps(summary))
    for group in ("P1", "P2", "P6"):
        subset = [c for c in cases if c["case"].startswith(group + ".")]
        print(f"{group}: {sum(c['pass'] for c in subset)}/{len(subset)}")
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()

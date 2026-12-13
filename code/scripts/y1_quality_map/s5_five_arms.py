"""PIJWM 2.5.0-S5. Fixed greedy prefixes on held-out frames 200-239.

python s5_five_arms.py --selftest
python s5_five_arms.py --frames 200-201 --out /home/ubuntu/ckpt/smoke.json

The six arm records share detector results for identical on-time sets.
An exact hindsight maximum needs a detection for every distinct set.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from math import comb, isfinite
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import numpy as np

import p4_delivery_labels as p4
from delivery_ledger import DeliveryLedger, Token
from p4_delivery_labels import age, gate, require


ARMS = ("A1", "A2", "A3", "A4", "A5", "Oracle")
BASE_SEED, DRAWS, FIRST = 0, 32, 200
BUDGET = 40_000
SERVICE = dict(M=1, p=0.05, c=40_000, delay_slots=0, mode="indep", enc_delay=0, L=8)
CONTEXT = ("k_ref", "bytes_ref", "energy_p95", "energy_med", "n_src_cand",
           "speed_mean", "speed_max", "n_agents", "yaw_rate_abs")
FEATURES = ["M", "p", "k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes",
            "src_frac_max", "n_src", "n_src_missing", "ego_present",
            "bytes_over_budget", "k_over_ref", *CONTEXT, "age0", "age1", "age2", "age3"]


def load_proxy(ctx):
    """Use proxy_export.py's exact trees, or train the same M-delta on S1."""
    path = p4.input_path("s9v3", "proxy_mdelta.json")
    if not path.is_file():
        import s5_train_g1b as train

        rows = age.read_json(p4.input_path("s9v3", "s5_s1.json"))["rows"]
        x, y, frames, anchors, names = train.build(rows, ctx)
        require(names == FEATURES and set(frames) == set(range(140, FIRST)),
                "unexpected M-delta training split or features")
        baseline = dict(zip(frames[anchors], y[anchors], strict=True))
        require(len(baseline) == sum(anchors) == 60, "missing or duplicate S1 anchors")
        return train.fit(x, y - [baseline[f] for f in frames]).predict

    from proxy_np import Proxy

    model = Proxy(path)
    require(model.features == FEATURES and len(model.trees) == 600 and model.lr == 0.05,
            "unexpected M-delta model")
    # Match sklearn's float32 input conversion before applying double precision thresholds.
    return lambda x: model.predict(np.asarray(x, dtype=np.float32))


def features(row, indices, context):
    # s5_dataset.delivery_features uses the full greedy row as the reference.
    slots = [row["slots"][i] for i in indices]
    sources = Counter(tuple(s[:2]) for s in slots)
    original = {tuple(s[:2]) for s in row["slots"]}
    types = Counter(s[0] for s in slots)
    ages = Counter(row["ages"][i] for i in indices)
    k, size = len(slots), sum(s[5] for s in slots)
    return [SERVICE["M"], SERVICE["p"], k, types["E"], types["V"], types["R"], types["D"],
            size, max(sources.values(), default=0) / max(1, k), len(sources),
            len(original - sources.keys()), int(types["E"] > 0), size / BUDGET, k / row["k"],
            *(context[name] for name in CONTEXT), *(ages[i] for i in range(4))]


def tokens_for(row, codec):
    # Preserve Gate A's v1 greedy order, including the recorded mixed content ages.
    return [Token("2025_05_06_08_16_50", f"{src}:{source}", row["frame"] * SERVICE["L"],
                  (bh, bw), codec, size)
            for src, source, bh, bw, _, size in row["slots"]]


def stream(seed, frame, draws):
    # The ledger consumes eight independent draws even for idle slots.
    # Seek from 200 so a subrange reproduces the same section of the trajectory.
    rng = Random(seed)
    for _ in range((frame - FIRST) * draws * 8):
        rng.random()
    return rng


def deliver(tokens, k, rng):
    selected = tokens[:k]
    ledger = DeliveryLedger(selected, BUDGET, **SERVICE)
    ledger.rng = rng
    ids = [t.id for t in selected]
    result = ledger.step(ids)
    p4.check_ledger(result)
    require(result.sent_bits == sum(t.bits for t in selected), "sent prefix charge mismatch")
    received = set(result.on_time_ids)
    indices = tuple(i for i, key in enumerate(ids) if key in received)
    require(len(indices) == len(result.on_time_ids), "unknown or duplicate on-time ID")
    require(sum(tokens[i].n_bytes for i in indices) * 8 == result.useful_bits,
            "bytes*8 != delivered_bits")
    return indices, result


def capacity_limits():
    # Cap in bytes: eight independent RBs of c bits, before block fragmentation.
    n, q = 8 * SERVICE["M"], 1 - SERVICE["p"]
    unit = SERVICE["c"] // 8
    cdf = 0.0
    for i in range(n + 1):
        cdf += comb(n, i) * q**i * (1 - q)**(n - i)
        if cdf >= 0.1:
            return n * q * unit, i * unit
    raise ArithmeticError("invalid service distribution")


def decide(row, tokens, context, predict):
    """A1-A5 see only the distribution, candidate metadata and sampled deliveries."""
    costs = list(accumulate(t.n_bytes for t in tokens))
    mean_cap, q10 = capacity_limits()
    k_max = bisect_right(costs, BUDGET)
    require(k_max == row["k"] == len(tokens) and costs[-1] == row["bytes"],
            "A1 differs from Gate A budget-full greedy")
    ks = dict(A1=k_max, A2=bisect_right(costs, mean_cap), A3=bisect_right(costs, q10))
    seeds = [BASE_SEED + 1000 * k + 7 for k in range(1, k_max + 1)]
    require(BASE_SEED not in seeds and len(set(seeds)) == k_max, "sampling seed overlap")
    samples = []
    for k, seed in enumerate(seeds, 1):
        rng = stream(seed, row["frame"], DRAWS)
        for _ in range(DRAWS):
            indices, _result = deliver(tokens, k, rng)
            samples.append(features(row, indices, context))
    x = np.asarray(samples, dtype=float)
    require(np.isfinite(x).all(), "nonfinite proxy inputs")
    u = predict(x).reshape(k_max, DRAWS)
    require(np.isfinite(u).all(), "nonfinite M-delta predictions")
    mean = u.mean(axis=1)
    worst = np.sort(u, axis=1)[:, :3].mean(axis=1)
    ks.update(A4=1 + int(np.argmax(mean)), A5=1 + int(np.argmax(mean - 0.5 * worst)))
    require(all(1 <= k <= k_max for k in ks.values()), "no feasible prefix")
    return ks


def replay(frame, tokens):
    """Two independent replays of every action on the common evaluation stream."""
    outcomes = {}
    mask = None
    for k in range(1, len(tokens) + 1):
        first = deliver(tokens, k, stream(BASE_SEED, frame, 1))
        require(first == deliver(tokens, k, stream(BASE_SEED, frame, 1)),
                f"replay mismatch frame={frame} k={k}")
        indices, result = first
        erased = [slot["erased"] for slot in result.per_slot]
        if mask is None:
            mask = erased
        require(erased == mask, "service depends on action")
        outcomes[k] = indices, result.useful_bits
    return outcomes


def oracle(scores):
    require(scores and all(isfinite(v) for v in scores.values()), "invalid Oracle scores")
    return max(scores, key=scores.get)


def references(frames):
    # P4 ends at 199. S2 repeats its M=1,p=0 treatment on the held-out window.
    saved = age.read_json(p4.input_path("s9v3", "s5_s2.json"))
    meta = saved["meta"]
    require(meta["budget_bytes"] == BUDGET and meta["layer"] == p4.LAYER
            and all(meta[key] == val for key, val in p4.SERVICE.items()), "S2 service mismatch")
    refs = {}
    for r in saved["rows"]:
        if r["frame"] in frames and not r["is_anchor"]:
            key = (r["frame"], r["M"], r["p"])
            require(key not in refs, "duplicate S2 reference")
            refs[key] = r
    return refs


def check_full(row, codec, reference):
    subset, _, equal = p4.deliver(row, codec, (1, 0))
    require(equal and subset["slots"] == row["slots"] and subset["ages"] == row["ages"]
            and (row["k"], row["bytes"], 8 * row["bytes"]) ==
            (reference["k"], reference["bytes"], reference["delivered_bits"]),
            f"frame={row['frame']} A1 lossless reference mismatch")


def selftest(rows, codec, ctx, predict, refs):
    count = matched = 0
    for frame, row in rows.items():
        tokens = tokens_for(row, codec)
        ks = decide(row, tokens, ctx[str(frame)], predict)
        outcomes = replay(frame, tokens)
        count += len(tokens) * DRAWS
        check_full(row, codec, refs[frame, 1, 0])
        require(ks["A1"] == len(row["slots"]), "A1 prefix mismatch")
        # CPU range check only. Match saved detector labels by exact tile IDs
        # and ages. Never impute unmeasured prefix scores.
        scores = {}
        for pair in ((1, 0), (1, 0.05), (4, 0.05)):
            saved = refs[(frame, *pair)]
            subset, record, _ = p4.deliver(row, codec, pair)
            require(record["delivered_bits"] == saved["delivered_bits"], "S2 replay mismatch")
            for k, (indices, _) in outcomes.items():
                if ([row["slots"][i] for i in indices] == subset["slots"]
                        and [row["ages"][i] for i in indices] == subset["ages"]):
                    scores[k] = saved["soft_f1"]
        require(len(scores) >= 2, "need two measured Oracle candidates for CPU test")
        matched += len(scores)
        ks["Oracle"] = oracle(scores)
        require(tuple(ks) == ARMS and all(1 <= k <= row["k"] for k in ks.values()),
                "arm outside [1,k_max]")
        print(f"frame={frame} k_max={row['k']} A1-A5={list(ks.values())[:5]} "
              f"Oracle(range test)={ks['Oracle']} measured_k={sorted(scores)}")
    print("PASS P1.1/P1.2/P1.3 integer max_error_bits=0 | bytes*8 == delivered_bits")
    print(f"PASS A1 budget-full {len(rows)}/3 | replay identical | "
          f"sampling seeds disjoint ({count} draws, 32/k)")
    print(f"PASS six arms k in range | Oracle range test: {matched} matched S2 labels | forwards=0")


def evaluate_frame(runtime, history, charges, encoded, row, codec, ks, reference):
    gate0, dataset, model, device = runtime
    frame = row["frame"]
    tokens = tokens_for(row, codec)
    outcomes = replay(frame, tokens)
    full = tuple(range(len(tokens)))
    check_full(row, codec, reference)
    gt_ref = None
    cache = {}

    def detect(indices):
        nonlocal gt_ref
        if indices not in cache:
            slots = [row["slots"][i] for i in indices]
            size = sum(slot[5] for slot in slots)
            subset = dict(row, slots=slots, ages=[row["ages"][i] for i in indices],
                          k=len(slots), bytes=size, bytes_remaining=BUDGET - size)
            sample, used = gate.assemble(gate0, dataset, frame, history, subset, charges, encoded)
            require(used == size, f"frame={frame} rendered byte mismatch")
            counts, score, gt = p4.detect(gate0, dataset, model, device, sample)
            if gt_ref is None:
                gt_ref = gt
            require(np.array_equal(gt_ref, gt), f"frame={frame} GT changed across prefixes")
            cache[indices] = counts, score, used
        return cache[indices]

    # Separate p=0 rendering check. Never replace a lossy A1 observation.
    counts, anchor, _ = detect(full)
    delta = abs(anchor - reference["soft_f1"])
    require(counts["gt"] == reference["gt"] and delta <= 0.01,
            f"ALERT frame={frame} lossless A1 vs S2 M=1,p=0 abs_diff={delta}")
    scores = {k: detect(indices)[1] for k, (indices, _) in outcomes.items()}
    ks["Oracle"] = oracle(scores)
    records, stats = {}, {}
    for name in ARMS:
        k = ks[name]
        require(1 <= k <= len(tokens), f"frame={frame} {name} k outside action space")
        indices, bits = outcomes[k]
        counts, score, size = cache[indices]
        require(size * 8 == bits, f"frame={frame} {name} bytes*8 != delivered_bits")
        records[name] = dict(frame=frame, k=k, k_max=len(tokens), bytes=size,
                             delivered_bits=bits, soft_f1=score, tp=int(sum(counts["tp"])),
                             fp=int(sum(counts["fp"])), gt=counts["gt"])
        stats[name] = counts
    diff = abs(records["A1"]["soft_f1"] - reference["soft_f1"])
    records["A1"].update(lossless_abs_diff=delta, abs_diff_vs_p0=diff)
    if diff > 0.01:
        print(f"ALERT frame={frame} A1 p=0.05 vs S2 p=0 abs_diff={diff:.6f} "
              f"lossless_abs_diff={delta:.6f}", file=sys.stderr, flush=True)
    return records, stats, len(cache)


def summarize(gate0, arms, stats, n):
    # P4 uses the same 2,000 sorted bootstrap samples across all arms.
    p4.summarize(gate0, list(arms.values()), [stats[name] for name in ARMS], n)
    for arm in arms.values():
        scores = sorted(r["soft_f1"] for r in arm["frames"])
        arm.update(mean_softf1=float(np.mean(scores)),
                   cvar10_softf1=float(np.mean(scores[:max(1, n // 10)])))


def run(args):
    signature, codec, rows, charges = p4.candidates(args)
    frames = args.frames
    ctx = age.read_json(p4.input_path("s9v3", "frame_ctx.json"))["rows"]
    predict = load_proxy(ctx)
    refs = references(frames)
    if args.selftest:
        selftest(rows, codec, ctx, predict, refs)
        return

    runtime = gate.runtime(signature)
    gate0, dataset, model, _ = runtime
    require(frames[-1] < len(dataset), "held-out window unavailable")
    meta = dict(frames=[frames[0], frames[-1]], n_frames=len(frames), layer=p4.LAYER,
                service=dict(SERVICE, d=SERVICE["delay_slots"]), budget_bytes=BUDGET,
                base_seed=BASE_SEED, proxy="M-delta GBDT", bootstrap=gate.BOOTSTRAPS,
                n_forwards=0, n_arm_records=0, lossless_reference="s5_s2.json M=1,p=0",
                oracle="exhaustive, one forward per distinct on-time set including p=0 check")
    arms = {name: dict(frames=[]) for name in ARMS}
    stats = {name: [] for name in ARMS}
    output = dict(meta=meta, arms=arms, checks={})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def count_forward(_model, _inputs):
        meta["n_forwards"] += 1

    model.register_forward_pre_hook(count_forward)
    indices = range(frames[0] - age.AGE_CAP, frames[-1] + 1)
    loader = gate.run_loader(gate0, dataset, indices, signature["seed"])
    history, encoded = {}, {}
    scene = None
    started = perf_counter()
    for expected, (frame, raw, routes) in zip(indices, loader, strict=True):
        require(expected == frame, f"expected {expected}, got {frame}")
        if scene is None:
            scene = raw["ego"]["scenario_index"]
        require(raw["ego"]["scenario_index"] == scene, f"scene changed at frame={frame}")
        history[frame] = raw, routes
        history.pop(frame - age.AGE_CAP - 1, None)
        encoded = {key: value for key, value in encoded.items() if key[0] in history}
        if frame < frames[0]:
            continue  # Only the requested window contributes detector records.

        row = rows[frame]
        ks = decide(row, tokens_for(row, codec), ctx[str(frame)], predict)
        before = meta["n_forwards"]
        records, raw_stats, unique = evaluate_frame(
            runtime, history, charges, encoded, row, codec, ks, refs[frame, 1, 0])
        require(meta["n_forwards"] - before == unique, f"frame={frame} forward count mismatch")
        for name in ARMS:
            arms[name]["frames"].append(records[name])
            stats[name].append(raw_stats[name])
        done = frame - frames[0] + 1
        meta["n_arm_records"] += len(records)
        require(meta["n_arm_records"] == done * len(ARMS), "missing arm records")
        if done % 5 == 0 or done == len(frames):
            age.write_json(args.out.with_suffix(".partial.json"), output)
            print(f"frames={done}/{len(frames)} forwards={meta['n_forwards']} "
                  f"seconds/frame={(perf_counter() - started) / done:.2f}", flush=True)

    summarize(gate0, arms, stats, len(frames))
    # These invariants are checked for every frame before its records are appended.
    output["checks"].update(A1_equals_budget_full=True, bytes_x8_ok=True,
                            replay_identical=True, sampling_seed_disjoint=True,
                            lossless_S2_match=True)
    age.write_json(args.out, output)
    print(f"saved {args.out} forwards={meta['n_forwards']} arm_records={meta['n_arm_records']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", default="200-239", help="inclusive 200-239 or a single frame")
    parser.add_argument("--out", type=Path, default=p4.HOME / "ckpt/s5_five_arms.json")
    parser.add_argument("--selftest", action="store_true", help="CPU only, fixed S2 frames 209-211")
    args = parser.parse_args()
    first, sep, last = args.frames.partition("-")
    if not first.isdecimal() or (sep and not last.isdecimal()):
        parser.error("expected N or N-M")
    start, end = int(first), int(last or first)
    if not FIRST <= start <= end <= 239:
        parser.error("expected 200 <= start <= end <= 239")
    args.frames = range(209, 212) if args.selftest else range(start, end + 1)
    args.rows = p4.input_path("s9v3", "s9_age_merged.json")
    args.v1 = p4.input_path("s9v2", "m200v3_5layer.json")
    return args


if __name__ == "__main__":
    run(parse_args())

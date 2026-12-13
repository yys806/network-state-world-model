"""PIJWM 2.4.3: replay fixed Gate A greedy rows under abstract service.

Run alongside gateA_u0_vs_greedy, gate0_block_v2, s9_age_gen and delivery_ledger.
Use --rows, --v1 and --gatea to locate the original Gate A inputs and results.
The seventh pass is a separate lossless anchor, even though (4, 0) is in the grid.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if Path("/home/ubuntu/code").is_dir():
    sys.path.append("/home/ubuntu/code")

import gateA_u0_vs_greedy as gate
import s9_age_gen as age
from delivery_ledger import COUNTERS, DeliveryLedger, Token


HOME = Path("/home/ubuntu")
OUTPUT = HOME / "ckpt/p4_labels_40k.json"
# Local pre-registration HEAD at export. The standalone script is uncommitted.
BASE_COMMIT = "df8a09399fcd35bd9d2584a748280e043756742b"
LAYER, BUDGET = "40k", 40_000
SERVICE = dict(c=40_000, delay_slots=0, mode="indep", enc_delay=0, L=8)
WINDOW = range(140, 200)
GRID = [(m, p) for m in (1, 2, 4) for p in (0, 0.05)]
ANCHOR = (4, 0)
LOG = logging.getLogger("p4")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def input_path(folder, name):
    for root in (age.PROJECT / "results" / folder, HOME / "ckpt" / folder,
                 HOME / "ckpt", HOME):
        if (root / name).is_file():
            return root / name
    return HOME / "ckpt" / folder / name


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--frames", default="140-199", help="inclusive subset of 140-199")
    parser.add_argument("--configs", help="subset, e.g. 1:0,1:0.05")
    parser.add_argument("--rows", type=Path, default=input_path("s9v3", "s9_age_merged.json"))
    parser.add_argument("--v1", type=Path, default=input_path("s9v2", "m200v3_5layer.json"))
    parser.add_argument("--gatea", type=Path, default=input_path("s9v3", "gateA_u0_vs_greedy.json"))
    args = parser.parse_args()
    try:
        start, end = map(int, args.frames.split("-"))
        require(start in WINDOW and end in WINDOW and start <= end, "expected 140 <= start <= end <= 199")
        args.frames = range(start, end + 1)
        if args.configs is None:
            args.configs = GRID + [ANCHOR]
        else:
            pairs = [item.split(":") for item in args.configs.split(",")]
            args.configs = [(int(m), float(p)) for m, p in pairs]
            require(len(set(args.configs)) == len(args.configs) and set(args.configs) <= set(GRID),
                    "expected distinct M:p pairs from the registered grid")
    except ValueError as exc:
        parser.error(str(exc))
    if args.selftest:
        args.frames, args.configs = WINDOW[:5], GRID + [ANCHOR]
    return args


def candidates(args):
    # Use Gate A's mixed greedy rows in their recorded order. No ranking table.
    merged = age.read_json(args.rows)
    signature = merged["meta"]["signature"]
    require(gate.file_hash(args.v1) == signature["v1_sha256"], "v1 candidate hash mismatch")
    original = gate.index_rows(age.read_json(args.v1)["rows"])
    mixed = gate.index_rows(merged["rows"])
    rows = {}
    for frame in args.frames:
        row = mixed[frame, LAYER, "greedy"]
        gate.audit_slots(row, original)
        rows[frame] = row

    # Gate A rechecks each sender charge against another observation of that tile.
    charges = defaultdict(dict)
    for table, index in (("mixed", mixed), ("zero", gate.index_rows(merged["zero_rows"]))):
        for key, row in index.items():
            if key[0] in rows and row["valid"]:
                for slot, delay in zip(row["slots"], row["ages"], strict=True):
                    charges[(key[0], *slot[:4], delay)][table, key] = slot[5]
    for row in rows.values():
        for slot, delay in zip(row["slots"], row["ages"], strict=True):
            gate.block_charge(charges, row, slot, delay)
    return signature, merged["meta"]["codec"], rows, charges


def reference(args, rows):
    saved = age.read_json(args.gatea)
    signature = saved["checkpoint"]["signature"]
    require(saved["layer"] == LAYER and saved["budget_bytes"] == BUDGET
            and signature["rows"] == gate.file_hash(args.rows), "Gate A reference input mismatch")
    records = [r for r in saved["per_frame"] if r["arm"] == "G" and r["frame"] in rows]
    require([r["frame"] for r in records] == list(rows), "missing, duplicate or unordered Gate A G frames")
    for r in records:
        row = rows[r["frame"]]
        require((r["k"], r["bytes"]) == (row["k"], row["bytes"]),
                f"Gate A greedy mismatch at frame {r['frame']}")
    return records


def check_ledger(result):
    r = result
    require(all(type(getattr(r, key)) is int for key in (*COUNTERS, "budget_bits", "service_bits")),
            "non-integer bit counter")
    require(r.sent_bits == r.recv_bits + r.lost_bits + r.inflight_bits, "P1.1 sent balance")
    require(r.recv_bits == r.useful_bits + r.partial_bits + r.expired_bits, "P1.2 received balance")
    require(0 <= r.sent_bits <= min(r.budget_bits, r.service_bits), "P1.3 service/budget bound")
    require(r.sent_bits == r.useful_bits + r.wasted_bits, "wasted bit balance")


def deliver(row, codec, config):
    frame = row["frame"]
    m, p = config
    # A single action at this observation. Content ages stay paired with their
    # slots for Gate A rendering. Only complete on-time deliveries enter it.
    tokens = [Token("2025_05_06_08_16_50", f"{src}:{source}", frame * SERVICE["L"],
                    (bh, bw), codec, size)
              for src, source, bh, bw, _, size in row["slots"]]
    ids = [t.id for t in tokens]
    ledger = DeliveryLedger(tokens, BUDGET, M=m, p=p, seed=frame + m, **SERVICE)
    result = ledger.step(ids)
    check_ledger(result)
    require(result.sent_bits == 8 * row["bytes"], "sender charge mismatch")
    received = set(result.on_time_ids)
    require(len(received) == len(result.on_time_ids) and received <= set(ids), "invalid delivery IDs")
    indices = [i for i, key in enumerate(ids) if key in received]
    slots = [row["slots"][i] for i in indices]
    size = sum(slot[5] for slot in slots)
    require(8 * size == result.useful_bits, "delivered byte mismatch")
    subset = dict(row, slots=slots, ages=[row["ages"][i] for i in indices],
                  k=len(slots), bytes=size, bytes_remaining=BUDGET - size)
    record = dict(frame=frame, on_time_ids=result.on_time_ids, n_blocks=len(slots),
                  sent_bits=result.sent_bits, delivered_bits=result.useful_bits, bytes=size)
    return subset, record, received == set(ids)


def selftest(args, rows, codec):
    count = full = losses = 0
    for frame, row in rows.items():
        for config in args.configs:
            _, record, equal = deliver(row, codec, config)
            count += 1
            losses += int(record["delivered_bits"] < record["sent_bits"])
            if config == ANCHOR:
                require(equal, f"anchor differs from greedy at frame {frame}")
                full += 1
    print(f"selftest frames=140-144 configs={len(args.configs)} checks={count} forwards=0")
    print(f"PASS P1.1/P1.2/P1.3 max_error_bits=0 | M=4,p=0 id_sets={full}/{full}")
    print(f"PASS bytes*8 == delivered_bits {count}/{count} | lossy_deliveries={losses}")


def detect(gate0, dataset, model, device, sample):
    # evaluate_arm retains TP/FP and GT only. Capture its own post_process
    # return once, before the official evaluator can mutate any arrays.
    post_process = dataset.post_process
    predictions = []

    def capture(*args, **kwargs):
        result = post_process(*args, **kwargs)
        boxes, scores = result[:2]
        if boxes is None or not boxes.numel():
            predictions.append(None)
        else:
            predictions.append((boxes.detach().cpu().numpy().copy(), scores.detach().cpu().numpy().copy()))
        return result

    with patch.object(dataset, "post_process", new=capture):
        _, raw, gt = gate.detection(gate0, dataset, model, device, sample)
    prediction, = predictions
    gt = gt.numpy()
    score = 0.0 if prediction is None else age.soft_f1(*prediction, age.pack_boxes(gt))
    require(math.isfinite(score), "nonfinite soft F1")
    return raw, float(score), gt


def segment_ap(gate0, records):
    # As in Gate A segment_aps, give the in-place evaluator fresh lists.
    stats = dict(tp=[v for r in records for v in r["tp"]],
                 fp=[v for r in records for v in r["fp"]],
                 gt=sum(r["gt"] for r in records), score=[])
    return gate.calculate_ap50(gate0, {0.5: stats})


def summarize(gate0, configs, stats, n):
    draws = np.random.default_rng(0).integers(n, size=(gate.BOOTSTRAPS, n))
    draws.sort(axis=1)  # paired chronological resamples, retaining repeats
    for config, records in zip(configs, stats, strict=True):
        require(len(records) == n, "incomplete frame coverage")
        config["segment_ap"] = segment_ap(gate0, records)
        aps = [segment_ap(gate0, [records[i] for i in draw]) for draw in draws]
        config["segment_ap_ci95"] = np.quantile(aps, [0.025, 0.975]).tolist()


def run(args):
    started = datetime.now(timezone.utc).isoformat()
    LOG.info("loading greedy candidates from %s and %s", args.rows, args.v1)
    signature, codec, rows, charges = candidates(args)
    if args.selftest:
        selftest(args, rows, codec)
        return

    frames, pairs = args.frames, args.configs
    n = len(frames)
    anchor = max((i for i, pair in enumerate(pairs) if pair == ANCHOR), default=None)
    ref = reference(args, rows) if anchor is not None else None
    LOG.info("loading frozen V2XViT and validation data")
    gate0, dataset, model, device = gate.runtime(signature)
    require(frames[-1] < len(dataset), "validation window unavailable")
    meta = dict(frames=[frames[0], frames[-1]], layer=LAYER, budget_bytes=BUDGET,
                **SERVICE, d=SERVICE["delay_slots"], configs=pairs, n_forwards=0, git_commit=BASE_COMMIT,
                script_sha256=gate.file_hash(Path(__file__)), started_at=started,
                finished_at=None, service_seed="frame + M", bootstrap=gate.BOOTSTRAPS)
    configs = [dict(M=m, p=p, is_anchor=i == anchor, frames=[], bytes_total=0, violations=[])
               for i, (m, p) in enumerate(pairs)]
    consistency = dict(anchor_equals_greedy_full=None, anchor_ap=None,
                       gateA_greedy_ap_same_frames=None, abs_diff=None)
    output = dict(meta=meta, configs=configs, consistency=consistency)
    partial = OUTPUT.with_suffix(".partial.json")
    stats = [[] for _ in pairs]
    matches = []

    def count_forward(_model, _inputs):
        meta["n_forwards"] += 1

    model.register_forward_pre_hook(count_forward)
    history, encoded = {}, {}
    indices = range(frames[0] - age.AGE_CAP, frames[-1] + 1)
    loader = iter(gate.run_loader(gate0, dataset, indices, signature["seed"]))
    scene = None
    for expected in indices:
        step = "load frame"
        try:
            frame, raw, routes = next(loader)
            require(frame == expected, f"unexpected frame {frame}")
            if scene is None:
                scene = raw["ego"]["scenario_index"]
            require(raw["ego"]["scenario_index"] == scene, "scene changed")
            history[frame] = raw, routes
            history.pop(frame - age.AGE_CAP - 1, None)
            encoded = {key: data for key, data in encoded.items() if key[0] in history}
            if frame < frames[0]:
                continue  # history only
            pos = frame - frames[0] + 1
            gt_ref = None
            for i, pair in enumerate(pairs):
                config = configs[i]
                step = f"ledger config={pair} anchor={i == anchor}"
                subset, record, equal = deliver(rows[frame], codec, pair)
                if pair == ANCHOR:
                    require(equal, "lossless delivery differs from greedy IDs")
                if i == anchor:
                    matches.append(equal)
                step = f"assemble config={pair}"
                sample, used = gate.assemble(gate0, dataset, frame, history, subset, charges, encoded)
                require(used == record["bytes"], "rendered bytes disagree with ledger")
                step = f"detect config={pair}"
                counts, f1, gt = detect(gate0, dataset, model, device, sample)
                if gt_ref is None:
                    gt_ref = gt
                require(np.array_equal(gt_ref, gt), "GT changed across configs")
                stats[i].append(counts)
                record.update(soft_f1=f1, tp=int(sum(counts["tp"])), fp=int(sum(counts["fp"])),
                              gt=counts["gt"], tp_by_box=counts["tp"], fp_by_box=counts["fp"])
                config["frames"].append(record)
                config["bytes_total"] += used
                if pos % 10 == 0 or pos == n:
                    step = f"progress AP config={pair}"
                    config["segment_ap"] = segment_ap(gate0, stats[i])
                    LOG.info("config=(%d,%g) frame=%d/%d ap_sofar=%.6f bytes=%d%s",
                             *pair, pos, n, config["segment_ap"], config["bytes_total"],
                             " anchor" if i == anchor else "")
            if pos % 10 == 0 or pos == n:
                step = "checkpoint"
                require(meta["n_forwards"] == pos * len(pairs), "unexpected forward count")
                age.write_json(partial, output)
        except Exception as exc:
            raise RuntimeError(f"frame={expected} step={step}: {exc}") from exc

    if anchor is not None:
        ap = configs[anchor]["segment_ap"]
        reference_ap = segment_ap(gate0, ref)
        diff = abs(ap - reference_ap)
        consistency.update(anchor_equals_greedy_full=len(matches) == n and all(matches),
                           anchor_ap=ap, gateA_greedy_ap_same_frames=reference_ap, abs_diff=diff)
        if diff > 0.01:
            LOG.error("ALERT rendering mismatch: anchor=%.8f GateA=%.8f abs_diff=%.8f > 0.01",
                      ap, reference_ap, diff)
            age.write_json(partial, output)
            raise ValueError("anchor AP consistency failed")
    LOG.info("computing %d frame bootstrap replicates", gate.BOOTSTRAPS)
    summarize(gate0, configs, stats, n)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    age.write_json(OUTPUT, output)
    LOG.info("saved %s forwards=%d", OUTPUT, meta["n_forwards"])


if __name__ == "__main__":
    options = parse_args()
    if not options.selftest:
        age.configure_log(HOME / "p4.log", LOG)
    try:
        run(options)
    except Exception:
        LOG.exception("P4 failed")
        raise SystemExit(1)

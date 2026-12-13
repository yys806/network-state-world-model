"""Build S5 detector-labelled rows from the fixed 40 kB greedy action.

python s5_dataset.py --frames 140-199
python s5_dataset.py --frames 200-239
python s5_dataset.py --frames 140-142 --configs 1:0,1:0.05,4:0.1 --out smoke.json
python s5_dataset.py --selftest

Each run adds a separate lossless anchor, including when 4:0 is in the grid.
The CPU check uses saved P4 detector results only for their original cases.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import p4_delivery_labels as p4
from p4_delivery_labels import age, gate, require


S1 = [(m, p) for m in (1, 2, 4) for p in (0.0, 0.05, 0.1)]
S2 = [(m, p) for m in (1, 4) for p in (0.0, 0.05)]
FEATURES = {"k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes", "src_frac_max",
            "n_src", "n_src_missing", "age_hist", "ego_present", "bytes_over_budget",
            "k_over_ref"}
LABELS = {"soft_f1", "tp", "fp", "gt"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--frames", default="140-199", help="inclusive range within S1 or S2")
    parser.add_argument("--configs", help="distinct grid pairs, e.g. 1:0,1:0.05,4:0.1")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.rows = p4.input_path("s9v3", "s9_age_merged.json")
    args.v1 = p4.input_path("s9v2", "m200v3_5layer.json")
    if args.selftest:
        args.frames, args.configs = range(140, 143), S1 + [p4.ANCHOR]
        return args

    try:
        first, sep, last = args.frames.partition("-")
        start, end = int(first), int(last if sep else first)
        if 140 <= start <= end <= 199:
            split, grid = "s1", S1
        elif 200 <= start <= end <= 239:
            split, grid = "s2", S2
        else:
            parser.error("expected a range within 140-199 or 200-239")
        args.frames = range(start, end + 1)
        pairs = grid
        if args.configs is not None:
            pairs = [(int(m), float(p)) for m, p in
                     (item.split(":") for item in args.configs.split(","))]
            if len(pairs) != len(set(pairs)) or not set(pairs) <= set(grid):
                parser.error(f"expected distinct M:p pairs from {split}")
    except ValueError as exc:
        parser.error(str(exc))
    args.configs = pairs + [p4.ANCHOR]
    args.out = args.out or p4.HOME / "ckpt" / f"s5_{split}.json"
    return args


class S1TenPercentLedger(p4.DeliveryLedger):
    """Extend only the S1 indep grid. The original sampler reads service.p at step()."""

    def __init__(self, *args, p, **kwargs):
        require(p == 0.1 and kwargs["mode"] == "indep", "unexpected S1 service")
        # The P4 constructor allowlist ends at 0.05. No draws occur in __init__.
        super().__init__(*args, p=0, **kwargs)
        self.service.p = p


def delivery_features(greedy, codec, pair, is_anchor):
    if pair[1] == 0.1:
        with patch.object(p4, "DeliveryLedger", S1TenPercentLedger):
            subset, record, equal = p4.deliver(greedy, codec, pair)
    else:
        subset, record, equal = p4.deliver(greedy, codec, pair)
    frame = greedy["frame"]
    if pair == p4.ANCHOR:
        require(equal, f"frame={frame}: lossless IDs differ from greedy")

    slots = subset["slots"]
    k = len(slots)
    size = sum(slot[5] for slot in slots)
    require(size * 8 == record["delivered_bits"], f"frame={frame} {pair}: delivered bit mismatch")
    # P4 source_id is type:row. The local ego row is outside the transmitted set.
    sources = Counter((s[0], s[1]) for s in slots)
    original = {(s[0], s[1]) for s in greedy["slots"]}
    types = Counter(s[0] for s in slots)
    ages = Counter(subset["ages"])
    row = dict(frame=frame, M=pair[0], p=pair[1], is_anchor=is_anchor,
               k=k, n_ego=types["E"], n_veh=types["V"], n_rsu=types["R"], n_drone=types["D"],
               bytes=size, delivered_bits=record["delivered_bits"],
               src_frac_max=max(sources.values()) / k if k else 0.0,
               n_src=len(sources), n_src_missing=len(original - sources.keys()),
               age_hist=[ages[i] for i in range(4)], ego_present=int(types["E"] > 0),
               bytes_over_budget=size / p4.BUDGET, k_over_ref=k / len(greedy["slots"]))
    require(sum(row["age_hist"]) == k == sum(row[f"n_{t}"] for t in ("ego", "veh", "rsu", "drone")),
            f"frame={frame} {pair}: invalid age or source counts")
    return subset, record["on_time_ids"], row


def add_labels(row, score, counts):
    row.update(soft_f1=score, tp=int(sum(counts["tp"])), fp=int(sum(counts["fp"])), gt=counts["gt"])
    require((FEATURES | LABELS) <= row.keys(), "incomplete S5 row")


def selftest(args, rows, codec):
    saved = age.read_json(p4.input_path("s9v3", "p4_labels_40k.json"))
    reference = {(r["frame"], c["M"], c["p"], c["is_anchor"]): r
                 for c in saved["configs"] for r in c["frames"] if r["frame"] in rows}
    checked = labelled = anchors = extra_losses = 0
    for frame, greedy in rows.items():
        sizes = {}
        for i, pair in enumerate(args.configs):
            anchor = i == len(args.configs) - 1
            _, ids, row = delivery_features(greedy, codec, pair, anchor)
            require(FEATURES <= row.keys(), "missing features")
            checked += 1
            anchors += int(anchor)
            sizes[pair] = row["bytes"]
            if pair[1] == 0.1:
                # Same frame + M seed, so increasing p can only remove blocks.
                lower = sizes[pair[0], 0.05]
                require(row["bytes"] <= lower, "non-monotone erasures")
                extra_losses += int(row["bytes"] < lower)
            else:
                ref = reference[(frame, *pair, anchor)]
                require(json.loads(json.dumps(ids)) == ref["on_time_ids"]
                        and row["bytes"] == ref["bytes"], "P4 delivery replay mismatch")
                add_labels(row, ref["soft_f1"], dict(tp=ref["tp_by_box"], fp=ref["fp_by_box"], gt=ref["gt"]))
                require(all(row[key] == ref[key] for key in LABELS), "P4 label mismatch")
                labelled += 1
    require(checked == 30 and labelled == 21 and anchors == 3 and extra_losses > 0, "incomplete selftest")
    print(f"selftest frames=140-142 configs={len(args.configs)} forwards=0")
    print(f"PASS P1.1/P1.2/P1.3 and bytes*8 == delivered_bits {checked}/30 | anchor IDs {anchors}/3")
    print(f"PASS features {checked}/30 | saved P4 IDs and soft_f1/tp/fp/gt {labelled}/21")
    print(f"PASS p=0.1 extra losses vs p=0.05 in {extra_losses}/9 cases")


def run(args):
    started = datetime.now(timezone.utc).isoformat()
    signature, codec, rows, charges = p4.candidates(args)
    if args.selftest:
        selftest(args, rows, codec)
        return

    frames, pairs = args.frames, args.configs
    gate0, dataset, model, device = gate.runtime(signature)
    require(frames[-1] < len(dataset), "validation window unavailable")
    meta = dict(frames=[frames[0], frames[-1]], configs=pairs, n_forwards=0,
                layer=p4.LAYER, budget_bytes=p4.BUDGET, **p4.SERVICE, d=p4.SERVICE["delay_slots"],
                started_at=started, finished_at=None)
    summaries = [dict(M=m, p=p, is_anchor=i == len(pairs) - 1) for i, (m, p) in enumerate(pairs)]
    output = dict(meta=meta, rows=[], by_config=summaries)
    stats = [[] for _ in pairs]

    def count_forward(_model, _inputs):
        meta["n_forwards"] += 1

    model.register_forward_pre_hook(count_forward)
    indices = range(frames[0] - age.AGE_CAP, frames[-1] + 1)
    loader = gate.run_loader(gate0, dataset, indices, signature["seed"])
    history, encoded = {}, {}
    scene = None
    for expected, (frame, raw, routes) in zip(indices, loader, strict=True):
        require(frame == expected, f"expected frame {expected}, got {frame}")
        if scene is None:
            scene = raw["ego"]["scenario_index"]
        require(raw["ego"]["scenario_index"] == scene, f"scene changed at frame {frame}")
        history[frame] = raw, routes
        history.pop(frame - age.AGE_CAP - 1, None)
        encoded = {key: value for key, value in encoded.items() if key[0] in history}
        if frame < frames[0]:
            continue  # History for rendering the first requested frame.

        gt_ref = None
        for i, pair in enumerate(pairs):
            anchor = summaries[i]["is_anchor"]
            try:
                subset, _, row = delivery_features(rows[frame], codec, pair, anchor)
                sample, used = gate.assemble(gate0, dataset, frame, history, subset, charges, encoded)
                require(used == row["bytes"], "rendered bytes disagree with ledger")
                counts, score, gt = p4.detect(gate0, dataset, model, device, sample)
                if gt_ref is None:
                    gt_ref = gt
                require(np.array_equal(gt_ref, gt), "GT changed across configurations")
                add_labels(row, score, counts)
                stats[i].append(counts)
                output["rows"].append(row)
                require(meta["n_forwards"] == len(output["rows"]), "expected one forward per row")
            except Exception as exc:
                raise RuntimeError(f"frame={frame} config={pair} anchor={anchor}: {exc}") from exc

        done = frame - frames[0] + 1
        if done % 10 == 0 or done == len(frames):
            for summary, records in zip(summaries, stats, strict=True):
                require(len(records) == done, "incomplete frame coverage")
                summary.update(segment_ap=p4.segment_ap(gate0, records), n_frames=done)
            age.write_json(args.out.with_suffix(".partial.json"), output)
            print(f"frames={done}/{len(frames)} forwards={meta['n_forwards']}", flush=True)

    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    age.write_json(args.out, output)
    print(f"saved {args.out} forwards={meta['n_forwards']}", flush=True)


if __name__ == "__main__":
    run(parse_args())

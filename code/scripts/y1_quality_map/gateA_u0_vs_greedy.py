"""PIJWM Gate A: pair frozen AirV2X AP50 at the registered 40 kB layer."""

import argparse
from collections import defaultdict
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from s9_age_gen import AGE_CAP, BUDGETS, BLOCKS, HEADER, read_json, row_key, write_json


ARMS = ("G", "U0")
LAYER = "40k"
MAX_FORWARDS = 220
BOOTSTRAPS = 2000
SESSION_SECONDS = 1500


class ByteMismatch(ValueError):
    pass


class StopRun(Exception):
    pass


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_rows(rows):
    index = {}
    for row in rows:
        key = row_key(row)
        if key in index:
            raise ValueError(f"duplicate candidate {key}")
        index[key] = row
    return index


def load_inputs(args):
    merged = read_json(args.rows)
    mixed = index_rows(merged["rows"])
    zero = index_rows(merged["zero_rows"])
    original = index_rows(read_json(args.v1)["rows"])
    with np.load(args.pred, allow_pickle=False) as data:
        frames, layers, kinds, scores = (data[key] for key in
                                         ("frame", "layer", "kind", "pred_zero_sn"))
    if scores.ndim != 1 or any(a.shape != scores.shape for a in (frames, layers, kinds)):
        raise ValueError("OOF prediction columns must be parallel one-dimensional arrays")
    keys = list(zip(frames.tolist(), layers.tolist(), kinds.tolist(), strict=True))
    predictions = dict(zip(keys, scores.tolist(), strict=True))
    if len(predictions) != len(keys):
        raise ValueError("duplicate OOF prediction keys")
    if [key for key in mixed if key in predictions] != [key for key in keys if key in mixed]:
        raise ValueError("OOF prediction order differs from the paired candidate rows")

    groups = defaultdict(dict)
    for frame, layer, kind in dict.fromkeys([*mixed, *zero, *predictions]):
        if layer == args.layer and args.start <= frame < args.start + args.frames:
            groups[frame][kind] = mixed.get((frame, layer, kind))

    # These are sender-side codec measurements made by s9_age_gen. Replay each
    # transmission against observations other than the selected mixed row.
    ledger = defaultdict(dict)
    for table, index in (("mixed", mixed), ("zero", zero)):
        for key, row in index.items():
            if key[0] not in groups or not row["valid"]:
                continue
            for slot, age in zip(row["slots"], row["ages"], strict=True):
                ledger[(key[0], *slot[:4], age)][table, key] = slot[5]
    return merged["meta"]["signature"], groups, predictions, original, ledger


def select_arms(frame, layer, candidates, predictions):
    greedy = candidates.get("greedy")
    if greedy is None:
        raise ValueError("G: missing greedy row")
    ranked = []
    for kind, row in candidates.items():
        key = frame, layer, kind
        score = predictions.get(key)
        if row is None or score is None or not math.isfinite(score):
            raise ValueError(f"U0: missing candidate or finite OOF score for {key}")
        ranked.append((score, row))
    return {"G": greedy, "U0": max(ranked, key=lambda item: item[0])[1]}


def audit_slots(row, original):
    key = row_key(row)
    v1 = original.get(key)
    if v1 is None:
        raise ValueError(f"missing v1 candidate {key}")
    slots, ages = row["slots"], row["ages"]
    trimmed = [tuple(slot) for slot in row.get("trimmed_blocks", [])]
    if not row["valid"] or not slots or len(slots) != row["k"] or len(ages) != len(slots):
        raise ValueError(f"invalid mixed candidate {key}")
    coords = [tuple(slot[:4]) for slot in slots]
    v1_coords = [tuple(slot[:4]) for slot in v1["slots"]]
    removed = set(trimmed)
    if (not v1["valid"] or len(v1_coords) != v1["k"] or len(set(v1_coords)) != len(v1_coords)
            or row.get("k_before_trim", row["k"]) != v1["k"]
            or len(trimmed) != len(removed) or removed - set(v1_coords)
            or coords != [coord for coord in v1_coords if coord not in removed]):
        raise ValueError(f"mixed candidate does not reproduce the recorded v1 subset {key}")
    for (src, row_id, bh, bw), age in zip(coords, ages, strict=True):
        if (src not in ("V", "R", "D") or type(row_id) is not int or row_id < 1
                or type(bh) is not int or not 0 <= bh < BLOCKS[0]
                or type(bw) is not int or not 0 <= bw < BLOCKS[1]
                or type(age) is not int or not 0 <= age <= AGE_CAP):
            raise ValueError(f"invalid source, tile or age in {key}")
    budget = BUDGETS[row["layer"]]
    for candidate in (v1, row):
        sizes = [slot[5] for slot in candidate["slots"]]
        if (any(type(size) is not int or size < HEADER for size in sizes)
                or sum(sizes) != candidate["bytes"] or candidate["bytes"] > budget):
            raise ByteMismatch(f"slot charges do not reconcile with the recorded budget for {key}")


def block_charge(ledger, row, slot, age):
    key = row_key(row)
    tile = (key[0], *slot[:4], age)
    observations = ledger.get(tile, {})
    other = {size for origin, size in observations.items() if origin != ("mixed", key)}
    if other != {slot[5]}:
        raise ByteMismatch(f"tile {tile}: selected {slot[5]} B, reference table charges {sorted(other)}")
    return next(iter(other))


def run_loader(gate0, dataset, indices, seed):
    class RoutedFrames(gate0.IndexedFrames):
        def __getitem__(self, position):
            frame = self.indices[position]
            random.seed(seed + frame)
            np.random.seed((seed + frame) % 2**32)
            gate0.torch.manual_seed(seed + frame)
            groups = []
            select = gate0.au.get_smallest_k_indices

            def capture(distances, limit):
                slots, ids = select(distances, limit)
                if len(ids):
                    groups.append(tuple(map(str, ids)))
                return slots, ids

            with patch.object(gate0.au, "get_smallest_k_indices", new=capture):
                _, sample, _ = super().__getitem__(position)
            ego = sample["ego"]
            present = [abbr for _, abbr in gate0.TYPES if ego[f"num_{abbr}"]]
            routes = [(abbr, slot, identity) for abbr, ids in zip(present, groups, strict=True)
                      for slot, identity in enumerate(ids)]
            return frame, sample, routes

    return gate0.DataLoader(RoutedFrames(dataset, indices), batch_size=1, shuffle=False,
                            num_workers=0, collate_fn=lambda batch: batch[0])


def unpack_points(voxels, select):
    features = voxels["voxel_features"][select]
    counts = voxels["voxel_num_points"][select]
    used = np.arange(features.shape[1]) < counts[:, None]
    return np.ascontiguousarray(features[used], dtype=np.float32)


def compact_metadata(ego, kept, count):
    # The V2XViT mask uses record_len. Keep the full padded shape and move the
    # removed sources behind the retained rows in every fusion input.
    dropped = [row for row in range(count) if row not in kept]
    for key in ("velocity", "time_delay", "infra", "prior_encoding", "spatial_correction_matrix"):
        if key in ego:
            array = np.asarray(ego[key])
            if len(array) < count:
                raise ValueError(f"{key} has fewer rows than the raw source count")
            ego[key] = array[kept + dropped + list(range(count, len(array)))]
    for key in ("pairwise_t_matrix", "pairwise_t_matrix_collab", "img_pairwise_t_matrix_collab"):
        if key in ego:
            array = np.asarray(ego[key])
            if array.ndim == 4 and array.shape[0] == array.shape[1] >= count:
                order = kept + dropped + list(range(count, len(array)))
                ego[key] = array[order][:, order]


def assemble(gate0, dataset, frame, history, row, ledger, encoded):
    raw, routes = history[frame]
    sample = copy.deepcopy(raw)
    ego = sample["ego"]
    selected = defaultdict(list)
    used = 0
    for slot, age in zip(row["slots"], row["ages"], strict=True):
        src, row_id, bh, bw = slot[:4]
        if row_id >= len(routes) or routes[row_id][0][0].upper() != src:
            raise ValueError(f"tile {(src, row_id, bh, bw)} disagrees with current source routing")
        abbr, _, identity = routes[row_id]
        past_frame = frame - age
        past, past_routes = history.get(past_frame, (None, ()))
        if past is None or past["ego"]["scenario_index"] != ego["scenario_index"]:
            raise ValueError(f"missing same-scene history for age {age}")
        cache_key = past_frame, abbr, identity
        if cache_key not in encoded:
            prior_slot = next((i for branch, i, source in past_routes
                               if branch == abbr and source == identity), None)
            if prior_slot is None:
                raise ValueError(f"source {identity} missing at frame {past_frame}")
            voxels = past["ego"][f"processed_lidar_features_{abbr}_list"][prior_slot]
            gate0.voxel_count(voxels)
            encoded[cache_key] = voxels, gate0.block_ids(voxels)
        voxels, block_ids = encoded[cache_key]
        points = unpack_points(voxels, block_ids == bh * gate0.BLOCK_COLS + bw)
        if abbr == "rsu" and age:
            # Same XY/yaw mapping as gate0.encode_old, on the selected sender tile.
            current_r, current_t = gate0.planar_pose(ego["ego_lidar_pose"])
            old_r, old_t = gate0.planar_pose(past["ego"]["ego_lidar_pose"])
            rotation = current_r.T @ old_r
            translation = current_r.T @ (old_t - current_t)
            points[:, :2] = points[:, :2] @ rotation.T + translation
        selected[row_id].append(points)
        used += block_charge(ledger, row, slot, age)
    if used != row["bytes"]:
        raise ByteMismatch(f"replayed {used} B, recorded {row['bytes']} B")

    kept = [0]
    for _, abbr in gate0.TYPES:
        point_key = f"original_lidar_vis_{abbr}_list"
        lidar_key = f"processed_lidar_features_{abbr}_list"
        merged_key = f"merged_lidar_features_dict_{abbr}"
        sources = list(ego[lidar_key][:1]) if abbr == "veh" else []
        clouds = list(ego[point_key][:1]) if abbr == "veh" else []
        for row_id, (branch, _, _) in enumerate(routes):
            if branch != abbr or row_id not in selected:
                continue
            points = np.concatenate(selected[row_id])
            if len(points):
                voxels = dataset.pre_processor.preprocess(points)
                if gate0.voxel_count(voxels):
                    sources.append(voxels)
                    clouds.append(points)
                    kept.append(row_id)
        ego[point_key] = clouds
        ego[lidar_key] = sources
        ego[merged_key] = dataset.merge_features_to_dict(sources)
        ego[f"num_{abbr}"] = len(sources)
    compact_metadata(ego, kept, len(routes))
    ego["num_cavs"] = len(kept)
    return sample, used


def calculate_ap50(gate0, stats):
    calculate = gate0.eval_utils.calculate_ap
    # Some AirV2X installs expose the frame-ordered evaluator with two args.
    args = (stats, 0.5, False) if len(inspect.signature(calculate).parameters) >= 3 else (stats, 0.5)
    ap50 = 100 * float(calculate(*args)[0])
    if not math.isfinite(ap50):
        raise ValueError("AP50 undefined: nonfinite official AP")
    return ap50


def detection(gate0, dataset, model, device, sample):
    stats, gt = gate0.evaluate_arm(dataset, model, device, sample)
    frame_stats = stats.get(0.5, {})
    if any(frame_stats.get(key) is None for key in ("tp", "fp", "gt")):
        raise ValueError("missing AP50 tp/fp/gt statistics")
    if not len(gt):
        raise ValueError("AP50 undefined: no GT boxes")
    # The official evaluator may accumulate TP/FP in place.
    raw = dict(tp=[float(value) for value in frame_stats["tp"]],
               fp=[float(value) for value in frame_stats["fp"]], gt=int(frame_stats["gt"]))
    return calculate_ap50(gate0, stats), raw, gt


def paired_summary(records):
    if not records:
        return dict(delta_mean=None, ci95=None, frames=0, defined_resamples=0)
    values = np.array([u0["ap50"] - g["ap50"] for g, u0 in records])
    draws = np.random.default_rng(0).integers(len(values), size=(BOOTSTRAPS, len(values)))
    return dict(delta_mean=float(values.mean()), ci95=np.quantile(values[draws].mean(axis=1),
                [0.025, 0.975]).tolist(), frames=len(values), defined_resamples=BOOTSTRAPS)


def segment_aps(gate0, pairs):
    aps = {}
    for arm, records in zip(ARMS, zip(*pairs), strict=True):
        # Frame-ordered AP uses TP/FP directly and does not read scores.
        stats = {0.5: dict(tp=[value for record in records for value in record["tp"]],
                           fp=[value for record in records for value in record["fp"]],
                           gt=sum(record["gt"] for record in records), score=[])}
        aps[arm] = calculate_ap50(gate0, stats)
    aps["delta"] = aps["U0"] - aps["G"]
    return aps


def segment_summary(pairs):
    if not pairs:
        return dict(G=None, U0=None, delta=None), dict(delta_mean=None, ci95=[None, None], resamples=0)
    import gate0_block_v2 as gate0

    segment = segment_aps(gate0, pairs)
    draws = np.random.default_rng(0).integers(len(pairs), size=(BOOTSTRAPS, len(pairs)))
    # Keep repeated frames while preserving chronological order for AP.
    draws.sort(axis=1)
    deltas = np.array([segment_aps(gate0, [pairs[i] for i in draw])["delta"] for draw in draws])
    return segment, dict(delta_mean=float(deltas.mean()), ci95=np.quantile(deltas, [0.025, 0.975]).tolist(),
                         resamples=BOOTSTRAPS)


def save(args, signature, state, secs, stop=None, *, final=True):
    frames = [state["frames"][frame] for frame in sorted(state["frames"], key=int)]
    pairs = []
    for result in frames:
        if not result["complete"] or result["errors"]:
            continue
        pair = tuple(result["arms"].get(arm, {}) for arm in ARMS)
        for arm, record in zip(ARMS, pair, strict=True):
            if any(record.get(key) is None for key in ("tp", "fp", "gt")):
                result["errors"][arm] = "missing AP50 tp/fp/gt statistics"
        if not result["errors"]:
            pairs.append(pair)
    errors = {frame: result["errors"] for frame, result in state["frames"].items() if result["errors"]}
    byte_checks = [check for result in frames for check in result["bytes"].values()]
    mismatches = byte_checks.count(False)
    output = dict(frames=args.frames, layer=args.layer, arms=list(ARMS), budget_bytes=BUDGETS[args.layer],
                  per_frame=[arm for pair in pairs for arm in pair], pairwise=paired_summary(pairs),
                  bytes_check=dict(mismatch=mismatches, checked=len(byte_checks)),
                  gt_boxes=sum(g["gt_boxes"] for g, _ in pairs), violations=mismatches,
                  secs=secs, errors=errors, ap50_units="percent", stop=stop,
                  bytes_basis="sender codec measurements replayed per selected source tile and age",
                  checkpoint=dict(signature=signature, **state))
    if final:
        output["segment"], output["segment_bootstrap"] = segment_summary(pairs)
        output["criteria"] = dict(primary="segment AP@0.5 delta CI lower > 0",
                                  ci95=output["segment_bootstrap"]["ci95"], verdict="computed_only")
    write_json(args.out, output)
    return output


def runtime(expected):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("frozen AirV2X inference requires CUDA")
    import gate0_block_v2 as gate0

    for key, filename in (("config_sha256", gate0.CONFIG), ("weights_sha256", gate0.WEIGHTS)):
        if file_hash(Path(filename)) != expected[key]:
            raise ValueError(f"frozen artifact differs from candidate generation: {filename}")
    if gate0.DATA != expected["data"] or not Path(gate0.DATA).is_dir():
        raise ValueError(f"candidate data unavailable at {gate0.DATA}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = gate0.yu.load_yaml(gate0.CONFIG)
    cfg["root_dir"] = cfg["validate_dir"] = gate0.DATA
    dataset = gate0.build_dataset(cfg, visualize=False, train=False)
    device = torch.device("cuda")
    model = gate0.train_utils.create_model(cfg)
    gate0.require(model.__class__.__module__ == "opencood.models.airv2x_v2xvit",
                  f"unexpected model: {model.__class__.__module__}")
    gate0.require(tuple(model.args["drone"]["modalities"]) == ("lidar",)
                  and "drone" in model.collaborators, "expected a LiDAR-only drone branch")
    state = torch.load(gate0.WEIGHTS, map_location="cpu")
    state = state.get("model_state_dict", state)
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    gate0.require(len(normalized) == len(state), "checkpoint key collision after stripping module.")
    model.load_state_dict(normalized, strict=True)
    return gate0, dataset, model.to(device).eval().requires_grad_(False), device


def evaluate(args, expected, groups, predictions, original, ledger, state, checkpoint, elapsed):
    pending = [frame for frame in range(args.start, args.start + args.frames)
               if not state["frames"].get(str(frame), {}).get("complete")]
    if not pending:
        return
    if state["forwards"] >= args.max_forwards:
        raise StopRun("max_forwards")
    gate0, dataset, model, device = runtime(expected)
    if pending[-1] >= len(dataset):
        raise ValueError(f"frame {pending[-1]} exceeds validation dataset length {len(dataset)}")

    def count_forward(_model, _inputs):
        if state["forwards"] >= args.max_forwards:
            raise StopRun("max_forwards")
        state["forwards"] += 1
        # Charge before the model runs so a killed process cannot reuse the call.
        checkpoint()

    model.register_forward_pre_hook(count_forward)
    indices = sorted({i for frame in pending for i in range(max(0, frame - AGE_CAP), frame + 1)})
    last_frame = pending[-1]
    pending = set(pending)
    history, encoded = {}, {}
    for frame, raw, routes in run_loader(gate0, dataset, indices, expected["seed"]):
        history[frame] = raw, routes
        history = {i: entry for i, entry in history.items() if i >= frame - AGE_CAP}
        encoded = {key: data for key, data in encoded.items() if key[0] in history}
        if frame not in pending:
            continue
        result = state["frames"].setdefault(str(frame), dict(arms={}, bytes={}, errors={}, complete=False))
        try:
            arms = select_arms(frame, args.layer, groups.get(frame, {}), predictions)
            scene = str(raw["ego"]["scenario_index"])
            if state.setdefault("scene", scene) != scene:
                raise ValueError(f"scene {scene} differs from the registered window's scene")
        except ValueError as exc:
            result["errors"]["selection"] = str(exc)
            arms = {}
        samples = {}
        for arm, row in arms.items():
            if arm in result["arms"]:
                continue
            try:
                audit_slots(row, original)
                samples[arm] = assemble(gate0, dataset, frame, history, row, ledger, encoded)
                result["bytes"][arm] = True
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, ByteMismatch):
                    result["bytes"][arm] = False
                result["errors"][arm] = str(exc)

        for arm, (sample, size) in samples.items():
            if result["errors"]:
                break
            if state["forwards"] >= args.max_forwards:
                raise StopRun("max_forwards")
            try:
                ap50, raw_stats, gt = detection(gate0, dataset, model, device, sample)
                gt_hash = hashlib.sha256(gt.contiguous().numpy().tobytes()).hexdigest()
                reference_gt = result.get("gt_sha256", gt_hash)
                if gt_hash != reference_gt:
                    raise ValueError("GT boxes differ between paired arms")
                result["gt_sha256"] = gt_hash
                result["arms"][arm] = dict(frame=frame, arm=arm, bytes=size, boxes=len(raw_stats["tp"]),
                                           gt_boxes=len(gt), ap50=ap50, k=arms[arm]["k"], **raw_stats)
                print(f"[{frame - args.start + 1}/{args.frames}] frame={frame} arm={arm} "
                      f"ap50={ap50:.6f} secs={elapsed():.1f}", flush=True)
            except (ValueError, RuntimeError) as exc:
                result["errors"][arm] = str(exc)
        for arm, error in result["errors"].items():
            print(f"[skip] frame={frame} arm={arm} {error}", flush=True)
        result["complete"] = True
        if (frame - args.start + 1) % 10 == 0:
            checkpoint()
        if state["forwards"] >= args.max_forwards and frame != last_frame:
            raise StopRun("max_forwards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rows", "pred", "v1", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--layer", choices=("20k", "40k", "60k", "120k"), default=LAYER)
    parser.add_argument("--start", type=int, default=140)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-forwards", type=int, default=MAX_FORWARDS)
    args = parser.parse_args()
    if args.start < 0 or args.frames < 1 or not 1 <= args.max_forwards <= MAX_FORWARDS:
        parser.error("require nonnegative start, positive frames and max-forwards in 1..220")
    if args.smoke:
        args.start, args.frames = 140, 5
        if not args.out.stem.endswith("_smoke"):
            args.out = args.out.with_stem(args.out.stem + "_smoke")
    if args.out.suffix != ".json" or args.out.resolve() in {p.resolve() for p in (args.rows, args.pred, args.v1)}:
        parser.error("out must be a separate JSON file")

    expected, groups, predictions, original, ledger = load_inputs(args)
    signature = dict(version=1, start=args.start, frames=args.frames, layer=args.layer, smoke=args.smoke,
                     rows=file_hash(args.rows), pred=file_hash(args.pred), v1=file_hash(args.v1))
    if signature["v1"] != expected["v1_sha256"]:
        raise ValueError("v1 table differs from the candidate generation signature")
    state, previous = dict(frames={}, forwards=0), 0.0
    if args.out.exists():
        saved = read_json(args.out)
        state = saved["checkpoint"]
        if state.pop("signature") != signature:
            raise ValueError("checkpoint inputs or frame window differ from this run")
        previous = saved["secs"]
    started = time.monotonic()

    def elapsed():
        return previous + time.monotonic() - started

    def checkpoint():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        return save(args, signature, state, elapsed(), final=False)

    def timeout(_signal, _stack):
        raise StopRun("timeout")

    alarm = getattr(signal, "SIGALRM", None)
    if alarm is not None:
        signal.signal(alarm, timeout)
        signal.alarm(SESSION_SECONDS)
    stop = None
    try:
        evaluate(args, expected, groups, predictions, original, ledger, state, checkpoint, elapsed)
    except StopRun as exc:
        stop = str(exc)
    except KeyboardInterrupt:
        stop = "interrupted"
    except Exception:
        if state["frames"]:
            checkpoint()
        raise
    finally:
        if alarm is not None:
            signal.alarm(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = save(args, signature, state, elapsed(), stop)
    if stop:
        print(f"STOPPED reason={stop} forwards={state['forwards']} saved={args.out}", flush=True)
        return 1
    paired = output["pairwise"]
    for arm in ARMS:
        records = [record for record in output["per_frame"] if record["arm"] == arm]
        gt_count = sum(record["gt"] for record in records)
        weighted = sum(record["ap50"] * record["gt"] for record in records) / gt_count if gt_count else None
        print(f"segment_check arm={arm} segment_ap={json.dumps(output['segment'][arm])} "
              f"weighted_frame_ap={json.dumps(weighted)}", flush=True)
    ci = json.dumps(output["segment_bootstrap"]["ci95"], separators=(",", ":"))
    delta = json.dumps(output["segment"]["delta"])
    print(f"DONE_OK frames={paired['frames']} seg_delta={delta} seg_ci={ci} "
          f"bytes_mismatch={output['bytes_check']['mismatch']} errors={len(output['errors'])}", flush=True)
    return int(bool(output["violations"]) or not paired["frames"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"ERROR: {exc}")

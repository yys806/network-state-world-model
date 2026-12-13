# -*- coding: utf-8 -*-
"""PIJWM 2.2.5 Gate 0。正式窗口为 0–199，使用 ns 和当前帧元数据。"""

import argparse
import copy
import inspect
import math
import os
import pdb
import random
import sys
import time
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")

import opencood.hypes_yaml.yaml_utils as yu
import opencood.utils.airv2x_utils as au
import opencood.utils.eval_utils as eval_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils

GRID_H, GRID_W = 200, 704
VOX, BLOCK_COLS, N_BLOCKS = 48, 15, 75
THRESHOLDS = (0.3, 0.5, 0.7)
TYPES = (("vehicle", "veh"), ("rsu", "rsu"), ("drone", "drone"))
VOXEL_KEYS = ("voxel_features", "voxel_coords", "voxel_num_points")
DRONE_LIST = "processed_lidar_features_drone_list"
DRONE_MERGED = "merged_lidar_features_dict_drone"
DRONE_POINTS = "original_lidar_vis_drone_list"
BATCH_LIDAR = "batch_merged_lidar_features_torch"
CONFIG = "/home/ubuntu/ckpt/v2xvit/config.yaml"
WEIGHTS = "/home/ubuntu/ckpt/v2xvit/best.pth"
DATA = "/home/ubuntu/val"
OUTPUT = "/home/ubuntu/ckpt/gate0"

ARMS = {
    "ref": (0, 0),
    "d1": (1, 75),
    "d2": (2, 75),
    "d3": (3, 75),
    "b1_20": (1, 15),
    "b1_50": (1, 38),
}
TARGETS = {"d1": -5.64, "d2": -8.91, "d3": -12.28}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class IndexedFrames(Dataset):
    """保留数据集筛选完成后的无人机物理 ID，顺序与体素列表相同。"""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        require(
            tuple(dataset.agent_order) == tuple(name for name, _ in TYPES),
            f"unexpected dataset type order: {dataset.agent_order}",
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        groups = []
        select = au.get_smallest_k_indices

        def capture(distances, limit):
            slots, ids = select(distances, limit)
            require(
                tuple(str(distances[i][0]) for i in slots)
                == tuple(str(source_id) for source_id in ids),
                f"frame {index}: retained indices and IDs disagree",
            )
            if len(ids):
                groups.append(tuple(str(source_id) for source_id in ids))
            return slots, ids

        with patch.object(au, "get_smallest_k_indices", new=capture):
            sample = self.dataset[index]

        ego = sample["ego"]
        counts = {abbr: int(ego[f"num_{abbr}"]) for _, abbr in TYPES}
        present = [abbr for _, abbr in TYPES if counts[abbr] > 0]
        require(
            [len(group) for group in groups] == [counts[abbr] for abbr in present],
            f"frame {index}: retained groups {groups}, counts {counts}",
        )
        all_ids = [source_id for group in groups for source_id in group]
        require(len(all_ids) == len(set(all_ids)), f"frame {index}: duplicate source ID")

        drone_ids = dict(zip(present, groups)).get("drone", ())
        require(
            len(drone_ids) == len(ego[DRONE_LIST]) == len(ego[DRONE_POINTS]),
            f"frame {index}: drone IDs, voxels and points disagree",
        )
        return index, sample, drone_ids


def new_stats():
    return {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in THRESHOLDS}


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    return value


def planar_pose(value):
    pose = np.asarray(value, dtype=float).reshape(-1)
    require(pose.size >= 6 and np.isfinite(pose[[0, 1, 4]]).all(), "invalid ego pose")
    yaw = np.deg2rad(pose[4])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array([[cosine, -sine], [sine, cosine]]), pose[:2].copy()


def point_snapshot(index, ego, ids, shift):
    return {
        "index": index,
        "scene": ego["scenario_index"],
        "ids": ids,
        "points": {
            source_id: np.asarray(points, dtype=np.float32).copy()
            for source_id, points in zip(ids, ego[DRONE_POINTS])
        },
        "pose": planar_pose(ego["ego_lidar_pose"]) if shift == "comp" else None,
    }


def voxel_count(voxels):
    coords = voxels["voxel_coords"]
    features = voxels["voxel_features"]
    points = voxels["voxel_num_points"]
    n = len(coords)
    require(
        coords.shape == (n, 3)
        and features.shape == (n, 32, 4)
        and points.shape == (n,)
        and np.issubdtype(coords.dtype, np.integer),
        f"invalid voxel arrays: {coords.shape}, {features.shape}, {points.shape}",
    )
    require(not n or (points.min() >= 1 and points.max() <= 32), "invalid voxel point count")
    return n


def block_ids(voxels):
    coords = voxels["voxel_coords"]
    z, row, col = coords.T
    require(
        bool(np.all(
            (z == 0) & (row >= 0) & (row < GRID_H) & (col >= 0) & (col < GRID_W)
        )),
        "expected drone coordinates [z,row,col] inside [1,200,704]",
    )
    return (row // VOX) * BLOCK_COLS + (col // VOX)


def encode_old(dataset, now, past, source_id, cache):
    key = (past["index"], source_id)
    if key in cache:
        return cache[key]

    raw = past["points"][source_id]
    if raw.size == 0:
        cache[key] = (None, "empty_points")
        return cache[key]

    require(raw.ndim == 2 and raw.shape[1] >= 4, f"invalid point cloud: {raw.shape}")
    points = np.array(raw[:, :4], dtype=np.float32, order="C", copy=True)
    if now["pose"] is not None:
        current_r, current_t = now["pose"]
        old_r, old_t = past["pose"]
        rotation = current_r.T @ old_r
        translation = current_r.T @ (old_t - current_t)
        points[:, :2] = points[:, :2] @ rotation.T + translation

    voxels = dataset.pre_processor.preprocess(points)
    if voxel_count(voxels):
        cache[key] = ({key: voxels[key].copy() for key in VOXEL_KEYS}, None)
    else:
        cache[key] = (None, "empty_voxels")
    return cache[key]


def mix_source(current, old, budget):
    current_ids, old_ids = block_ids(current), block_ids(old)
    current_counts = np.bincount(current_ids, minlength=N_BLOCKS)
    old_counts = np.bincount(old_ids, minlength=N_BLOCKS)
    old_only = np.where(current_counts == 0, old_counts, 0)
    order = np.lexsort((np.arange(N_BLOCKS), -old_only, -current_counts))

    selected = np.zeros(N_BLOCKS, dtype=bool)
    selected[order[:budget]] = True
    drop, take = selected[current_ids], selected[old_ids]
    removed, added = int(drop.sum()), int(take.sum())
    mixed = {
        key: np.concatenate((current[key][~drop], old[key][take]), axis=0)
        for key in VOXEL_KEYS
    }
    active = int(np.count_nonzero(selected & ((current_counts + old_counts) > 0)))
    return mixed, Counter(selected=budget, active=active, removed=removed, added=added)


def equal_voxels(left, right):
    """按空间坐标比较，忽略拼接造成的体素行重排。"""
    if left is right:
        return True
    if len(left["voxel_coords"]) != len(right["voxel_coords"]):
        return False

    def order(voxels):
        z, row, col = voxels["voxel_coords"].T
        return np.lexsort((col, row, z))

    li, ri = order(left), order(right)
    return all(np.array_equal(left[key][li], right[key][ri]) for key in VOXEL_KEYS)


def assemble(dataset, ego, now, past, arm, cache, trace):
    age, budget = ARMS[arm]
    note = Counter()
    sources = ego[DRONE_LIST]
    if not age or not sources:
        return note, sources

    note["sources"] = len(sources)
    if past is None or past["scene"] != now["scene"]:
        note["no_history"] = len(sources)
        return note, sources

    old_slots = {source_id: slot for slot, source_id in enumerate(past["ids"])}
    result = list(sources)
    for slot, (source_id, current) in enumerate(zip(now["ids"], sources)):
        old_slot = old_slots.get(source_id)
        if old_slot is None:
            note["missing_id"] += 1
        elif old_slot != slot:
            note["moved_slot"] += 1

        if trace or old_slot != slot:
            print(
                f"[route] frame={now['index']} arm={arm} old={past['index']} "
                f"now_slot={slot} old_slot={old_slot} id={source_id}",
                flush=True,
            )
        if old_slot is None:
            continue

        old, reason = encode_old(dataset, now, past, source_id, cache)
        if reason is not None:
            note[reason] += 1
            continue

        mixed, counts = mix_source(current, old, budget)
        n = voxel_count(mixed)
        if n == 0 or (len(sources) == 1 and n == 1):
            note["empty_mix" if n == 0 else "single_pillar"] += 1
            continue

        if budget == N_BLOCKS:
            require(
                all(np.array_equal(mixed[key], old[key]) for key in VOXEL_KEYS),
                f"{arm}: full-block endpoint differs from the encoded old source",
            )
        result[slot] = mixed
        note.update(counts)
        note["applied"] += 1
        if not equal_voxels(current, mixed):
            note["changed"] += 1

    if note["applied"]:
        ego[DRONE_LIST] = result
        ego[DRONE_MERGED] = dataset.merge_features_to_dict(result)
    return note, result


def check_merge(ego):
    sources = ego[DRONE_LIST]
    merged = ego[DRONE_MERGED]
    for key in VOXEL_KEYS:
        rows = merged.get(key, ())
        require(len(rows) == len(sources), f"drone merge has wrong number of {key} rows")
        for slot, (row, source) in enumerate(zip(rows, sources)):
            require(
                row is source[key] or np.array_equal(row, source[key]),
                f"drone merge changed {key} at slot {slot}",
            )


def check_batch(raw, batch):
    total = 0
    for name, abbr in TYPES:
        expected = int(raw[f"num_{abbr}"])
        sources = raw[f"processed_lidar_features_{abbr}_list"]
        branch = batch[name]
        record = branch["record_len"].tolist()
        require(expected == len(sources) and record == [expected], f"{name}: record_len mismatch")
        total += expected
        require(list(branch["batch_idxs"]) == ([0] if expected else []),
                f"{name}: incorrect batch_idxs")
        lidar = branch[BATCH_LIDAR]
        if not expected:
            require(lidar is None, f"{name}: unexpected lidar payload for zero sources")
            continue

        lengths = [voxel_count(source) for source in sources]
        require(all(lengths), f"{name}: empty source, counts={lengths}")
        n = sum(lengths)
        require(n >= 2, f"{name}: VFE has only one pillar")
        coords = lidar["voxel_coords"]
        require(
            coords.shape == (n, 4)
            and lidar["voxel_features"].shape == (n, 32, 4)
            and lidar["voxel_num_points"].shape == (n,),
            f"{name}: inconsistent collated voxel arrays",
        )

        offset = 0
        for slot, (source, length) in enumerate(zip(sources, lengths)):
            rows = coords[offset:offset + length]
            require(
                bool(torch.all(rows[:, 0] == slot))
                and torch.equal(rows[:, 1:], torch.as_tensor(source["voxel_coords"])),
                f"{name}: wrong collated source or coordinate order at slot {slot}",
            )
            offset += length

    require(
        int(raw["num_veh"]) >= 1
        and total == int(raw["num_cavs"])
        and batch["record_len"].tolist() == [total],
        "top-level record_len does not match the typed source counts",
    )


def forbid_debugger(*args, **kwargs):
    raise RuntimeError("model entered pdb after a failed invariant")


def corner_tensor(value):
    return (
        torch.is_tensor(value)
        and value.ndim == 3
        and tuple(value.shape[1:]) == (8, 3)
        and bool(torch.isfinite(value).all())
    )


def evaluate_arm(dataset, model, device, sample):
    check_merge(sample["ego"])
    batch = dataset.collate_batch_test([sample])
    check_batch(sample["ego"], batch["ego"])
    batch["ego"] = to_device(batch["ego"], device)

    with torch.no_grad(), patch.object(pdb, "set_trace", new=forbid_debugger):
        output = model(batch["ego"])
        result = dataset.post_process(batch, {"ego": output})

    require(isinstance(result, (list, tuple)) and len(result) == 7,
            "unexpected AirV2X detection post_process return")
    pred, score, gt = result[0], result[1], result[4]
    require(corner_tensor(gt), "post_process[4] is not a valid GT corner tensor")

    if pred is None or (torch.is_tensor(pred) and pred.ndim > 0 and len(pred) == 0):
        require(score is None or (torch.is_tensor(score) and score.numel() == 0),
                "empty prediction has nonempty scores")
        pred, score = None, None
    else:
        require(corner_tensor(pred), "invalid prediction corners")
        require(
            torch.is_tensor(score) and score.shape == (len(pred),)
            and bool(torch.isfinite(score).all()),
            "prediction scores do not match prediction boxes",
        )
        pred, score = pred.detach().cpu(), score.detach().cpu()

    gt = gt.detach().cpu()
    frame_stats = new_stats()
    n_pred = 0 if pred is None else len(pred)
    for th in THRESHOLDS:
        eval_utils.caluclate_tp_fp(pred, score, gt, frame_stats, th)
        values = frame_stats[th]
        require(
            len(values["tp"]) == len(values["fp"]) == n_pred
            and values["gt"] == len(gt),
            f"invalid frame AP accounting at IoU {th}",
        )
    return frame_stats, gt


def add_stats(total, frame):
    for th in THRESHOLDS:
        total[th]["tp"].extend(frame[th]["tp"])
        total[th]["fp"].extend(frame[th]["fp"])
        total[th]["score"].extend(frame[th]["score"])
        total[th]["gt"] += frame[th]["gt"]


def report(args, stats, totals, errors, paired, distinct_blocks, scenarios):
    print("\n=== Gate0 AP@0.5 ===", flush=True)
    complete = paired == args.frames
    gt_total = stats["ref"][0.5]["gt"]
    print(
        f"[coverage] requested={args.frames} paired={paired} gt={gt_total} "
        f"block_arms_distinct_frames={distinct_blocks} scenes={len(scenarios)} "
        f"errors={dict(errors)}",
        flush=True,
    )

    values = {}
    for arm in ARMS:
        ap_stats = stats[arm]
        print(f"[exposure] {arm} {dict(totals[arm])}", flush=True)
        if not gt_total:
            print(f"  {arm:<6} AP50=NA", flush=True)
            continue

        working = copy.deepcopy(ap_stats)
        if complete:
            directory = os.path.join(OUTPUT, arm)
            os.makedirs(directory, exist_ok=True)
            value = eval_utils.eval_final_results(working, directory)[1]
        else:
            value = eval_utils.calculate_ap(working, 0.5)[0]
        value = float(value) * 100
        require(math.isfinite(value), f"{arm}: non-finite AP50")
        values[arm] = value
        delta = "" if arm == "ref" else f"  Δ={value - values['ref']:+.2f}"
        print(f"  {arm:<6} AP50={value:.2f}{delta}", flush=True)

    if not complete or not gt_total:
        print("[Gate0] INCOMPLETE，以上 AP 仅供配对子集诊断。", flush=True)
        return 1
    if (args.start, args.frames, args.shift) != (0, 200, "ns"):
        print("[Gate0] DIAGNOSTIC，正式口径为 0–199 ns。", flush=True)
        return 0
    if len(scenarios) != 1:
        print("[Gate0] INCOMPLETE，正式窗口跨场景。", flush=True)
        return 1

    deltas = {arm: values[arm] - values["ref"] for arm in TARGETS}
    reproduce = all(abs(deltas[arm] - target) <= 1.0 for arm, target in TARGETS.items())
    ordered = values["ref"] >= values["b1_20"] >= values["b1_50"] >= values["d1"]
    exposed = distinct_blocks > 0 and all(totals[arm]["changed"] > 0 for arm in ARMS if arm != "ref")
    print(f"[Gate0] reproduce={reproduce} ordered={ordered} exposed={exposed}", flush=True)
    passed = reproduce and ordered and exposed
    print(f"[Gate0] {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--shift", choices=("ns", "comp"), default="ns",
                        help="ns=不补偿；comp=沿用自车 XY/yaw 点云变换，仅供诊断")
    args = parser.parse_args()
    if args.start < 0 or args.frames <= 0 or args.warmup < 0:
        parser.error("require --start >= 0, --frames > 0 and --warmup >= 0")

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg = yu.load_yaml(CONFIG)
    cfg["root_dir"] = cfg["validate_dir"] = DATA
    dataset = build_dataset(cfg, visualize=False, train=False)
    low = max(0, args.start - args.warmup)
    stop = args.start + args.frames
    if stop > len(dataset):
        parser.error(f"window ends at {stop - 1}, dataset has {len(dataset)} frames")

    loader = DataLoader(
        IndexedFrames(dataset, range(low, stop)),
        batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda batch: batch[0],
    )
    device = torch.device("cuda")
    model = train_utils.create_model(cfg)
    require(model.__class__.__module__ == "opencood.models.airv2x_v2xvit",
            f"unexpected model: {model.__class__.__module__}")
    require(tuple(model.args["drone"]["modalities"]) == ("lidar",)
            and "drone" in model.collaborators, "expected a LiDAR-only drone branch")
    state = torch.load(WEIGHTS, map_location="cpu")
    state = state.get("model_state_dict", state)
    normalized = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    require(len(normalized) == len(state), "checkpoint key collision after stripping module.")
    model.load_state_dict(normalized, strict=True)
    model.to(device).eval()

    print(
        f"# Gate0 score={args.start}-{stop - 1} preload={args.start - low} "
        f"shift={args.shift} workers=0 arms={list(ARMS)}",
        flush=True,
    )
    print(
        f"[source] dataset={inspect.getfile(type(dataset))} "
        f"preprocess={inspect.getfile(type(dataset.pre_processor))} "
        f"model={inspect.getfile(type(model))} eval={eval_utils.__file__} "
        f"checkpoint={WEIGHTS} strict=ok",
        flush=True,
    )

    stats = {arm: new_stats() for arm in ARMS}
    totals = {arm: Counter() for arm in ARMS}
    history, errors, scenarios = {}, Counter(), set()
    paired = distinct_blocks = 0
    t0 = time.monotonic()

    for index, raw, ids in loader:
        now = point_snapshot(index, raw["ego"], ids, args.shift)
        if index >= args.start:
            # 隔离后续 preprocess 与 collate；每臂也拥有自己的工作样本。
            base = copy.deepcopy(raw)
            cache, records, notes, block_inputs = {}, {}, {}, {}
            reference_gt = None
            scenarios.add(now["scene"])
            trace = index < args.start + 4

            for arm, (age, _) in ARMS.items():
                try:
                    sample = copy.deepcopy(base)
                    note, drone_inputs = assemble(
                        dataset, sample["ego"], now, history.get(index - age),
                        arm, cache, trace,
                    )
                    frame_stats, gt = evaluate_arm(dataset, model, device, sample)
                    if arm == "ref":
                        reference_gt = gt
                    if reference_gt is not None:
                        require(torch.equal(gt, reference_gt), "GT differs from ref")
                    records[arm], notes[arm] = frame_stats, note
                    if arm.startswith("b"):
                        block_inputs[arm] = drone_inputs
                except Exception as exc:
                    errors[arm] += 1
                    print(f"[skip] frame={index} arm={arm} {type(exc).__name__}: {exc}",
                          flush=True)
                    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()

            if len(records) == len(ARMS):
                distinct = any(
                    not equal_voxels(left, right)
                    for left, right in zip(block_inputs["b1_20"], block_inputs["b1_50"])
                )
                distinct_blocks += int(distinct)
                for arm in ARMS:
                    add_stats(stats[arm], records[arm])
                    totals[arm].update(notes[arm])
                paired += 1
                if trace:
                    print(f"[frame] {index} gt={len(reference_gt)} "
                          f"exposure={notes} block_inputs_distinct={distinct}", flush=True)
            else:
                print(f"[unpaired] frame={index} successful_arms={list(records)}", flush=True)

        history[index] = now
        history.pop(index - 3, None)
        if index >= args.start and (index - args.start) % 2 == 0:
            print(f"[{index - args.start + 1}/{args.frames}] frame={index} "
                  f"paired={paired} elapsed={time.monotonic() - t0:.0f}s", flush=True)

    return report(args, stats, totals, errors, paired, distinct_blocks, scenarios)


if __name__ == "__main__":
    sys.exit(main())

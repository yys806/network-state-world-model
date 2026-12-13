#!/usr/bin/env python3
"""PIJWM 2.2.5: frozen V2XViT, paired v1 tiles, and uncompensated ages.

Each history entry is encoded from that frame's LiDAR voxels. Match remote
sources by physical ID as in Gate 0, then cut the cached pre-fusion features
at the v1 tile boundaries (48 voxels / 24 BEV cells). Keep current ego,
prior channels, fusion mask, spatial matrices, and detection targets.

Use v1 zero-age energy to order shared deletions and current codec
measurements to enforce each arm's budget.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import cache
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
import time
from unittest.mock import patch
import zlib

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
V1 = PROJECT / "results/s9v2/m200v3_5layer.json"
BUDGETS = {"20k": 20_000, "40k": 40_000, "60k": 60_000, "120k": 120_000}
PRESSURE = ("60k", "120k")
DOSES = (0, 25, 50, 75, 100)
DEFAULT_START, DEFAULT_FRAMES, SMOKE_FRAMES = 40, 200, 3
TYPES = (("vehicle", "veh", "V"), ("rsu", "rsu", "R"), ("drone", "drone", "D"))
GRID, TILE, BLOCKS = (100, 352), 24, (5, 15)
AGE_P, AGE_CAP, TAU, BITS, HEADER = 0.4, 3, 0.10, 8, 8
FALLBACK_LIMIT, ZERO_AGE_MIN_MATCH = 0.05, 0.995
SOFT_F1_BATCH_TOL = 1e-3
ZERO_AGE_ENERGY_TOL, V1_TABLE_REL_ENERGY_WARN = 1e-6, 1e-3
V1_TABLE_P95_WARN_MULTIPLIER = 3
TRIM_RULE = "v1_zero_age_energy_ascending_then_src_row_bh_bw; shared_cap; pressure_restrict_permutation"
FALLBACK_KEYS = ("fallback_new", "fallback_returned", "fallback_missing_history")
LOG = logging.getLogger("s9_age_gen")


def parse_layers(value):
    requested = {layer.strip() for layer in value.split(",")}
    invalid = requested - BUDGETS.keys()
    if invalid:
        raise argparse.ArgumentTypeError(f"invalid layers {sorted(invalid)}; valid layers: {', '.join(BUDGETS)}")
    return tuple(layer for layer in BUDGETS if layer in requested)


def matches_signature(saved, expected):
    # Checkpoints written before --layers always used all four budgets.
    return {"layers": list(BUDGETS), **saved} == expected


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, writer):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, data):
    atomic_write(path, lambda f: f.write(json.dumps(data, allow_nan=False).encode("utf-8")))


def configure_log(path, logger):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")],
        force=True,
    )
    logger.info("log=%s", path)


def row_key(row):
    return row["frame"], row["layer"], row["kind"]


def block_hash(slots):
    coordinates = sorted(tuple(s[:4]) for s in slots)
    return hashlib.sha256(json.dumps(coordinates, separators=(",", ":")).encode()).hexdigest()


def load_candidates(data, frames, layers=BUDGETS):
    grouped = {f: [] for f in frames}
    seen = set()
    for row in data["rows"]:
        frame, layer, kind = row_key(row)
        if frame not in grouped or layer not in layers:
            continue
        slots = row["slots"]
        if (row_key(row) in seen or not row["valid"] or len(slots) != row["k"]
                or row["bytes"] != sum(s[5] for s in slots) or row["bytes"] > BUDGETS[layer]
                or len({tuple(s[:4]) for s in slots}) != len(slots)):
            raise ValueError(f"invalid v1 candidate {row_key(row)}")
        for src, row_id, bh, bw, energy, size in slots:
            if (src not in ("V", "R", "D") or row_id < 1 or not 0 <= bh < BLOCKS[0]
                    or not 0 <= bw < BLOCKS[1] or not math.isfinite(energy) or size < HEADER):
                raise ValueError(f"invalid v1 slot {row_key(row)}: {(src, row_id, bh, bw)}")
        grouped[frame].append(row)
        seen.add((frame, layer, kind))
    for f in frames:
        for layer in layers:
            if (f, layer, "greedy") not in seen:
                raise ValueError(f"missing v1 greedy row: frame={f} layer={layer}")
    return grouped


class AgeField:
    def __init__(self, seed, state=None):
        self.rng = np.random.default_rng(seed)
        self.tables = {}
        self.present = set()
        if state is not None:
            self.rng.bit_generator.state = state["rng"]
            self.tables = {key: np.array(value, np.uint8) for key, value in state["tables"].items()}
            self.present = set(state["present"])

    def step(self, present):
        present = set(present)
        resets = {}
        for source in sorted(present):
            if source not in self.present:
                resets[source] = "fallback_returned" if source in self.tables else "fallback_new"
                self.tables[source] = np.zeros(BLOCKS, np.uint8)
                continue
            grid = self.tables[source]
            np.minimum(grid + 1, AGE_CAP, out=grid)
            grid[self.rng.random(BLOCKS) < AGE_P] = 0
        self.present = present
        return resets

    def state(self):
        return {"rng": self.rng.bit_generator.state,
                "present": sorted(self.present),
                "tables": {key: value.tolist() for key, value in self.tables.items()}}


def encoded_block(tile):
    """Symmetric per-tile INT8, relative magnitude cutoff, 8 B index/scale header."""
    peak = float(np.max(np.abs(tile)))
    scale = max(peak / 127, 1e-8)
    kept = np.where(np.abs(tile) >= TAU * peak, tile, 0.0)
    return np.rint(kept / scale).clip(-127, 127).astype(np.int8), scale


def local_block_bytes(tile):
    if not np.any(tile):
        return HEADER
    quantized, _ = encoded_block(tile)
    return HEADER + len(zlib.compress(quantized.tobytes(), level=6))


def decode_block(tile):
    """Match the v2 detector's per-block quantization before attention."""
    peak = max(float(np.max(np.abs(tile))), 1e-8)
    scale = np.float32(peak / 127)
    kept = np.where(np.abs(tile) >= TAU * peak, tile, 0.0)
    return np.rint(kept / scale).clip(-127, 127) * scale


def tile_slice(bh, bw):
    return slice(bh * TILE, (bh + 1) * TILE), slice(bw * TILE, (bw + 1) * TILE)


def pressure_kind(dose):
    return f"pressure_d{dose:02d}"


def pressure_count(k, dose):
    return (k * dose + 50) // 100


def stale_ratio(slots, ages):
    used = sum(slot[5] for slot in slots)
    return sum(slot[5] for slot, age in zip(slots, ages, strict=True) if age > 0) / used if used else 0.0


def block_stats(slots, ages, cap):
    used = sum(s[5] for s in slots)
    return dict(slots=slots, ages=ages, k=len(slots), bytes=used, bytes_remaining=cap - used,
                valid=bool(slots) and used <= cap, stale_ratio=stale_ratio(slots, ages),
                stale_block_fraction=sum(age > 0 for age in ages) / len(slots) if slots else 0.0)


def trim_rows(reference, original, rebuild=None):
    """Drop the same v1 coordinates from each arm until every arm fits."""
    cap = BUDGETS[reference["layer"]]
    slots = reference["slots"]
    keep = list(range(len(slots)))
    removed = []
    rows = original
    if keep and any(row["bytes"] > cap for row in rows):
        order = sorted(keep, key=lambda i: (slots[i][4], *slots[i][:4]))
        for index in order[:-1]:
            keep.remove(index)
            removed.append(index)
            if rebuild is None:
                rows = [{**row, **block_stats([row["slots"][i] for i in keep],
                                              [row["ages"][i] for i in keep], cap)}
                        for row in original]
            else:
                rows = rebuild(keep)
            if all(row["bytes"] <= cap for row in rows):
                break
    if not keep or any(row["bytes"] > cap for row in rows):
        arms = ["mixed", "zero_age"] if rebuild is None else [r["kind"] for r in rows]
        raise ValueError(f"no nonempty common subset along the trim order for {row_key(reference)}: cap={cap}, "
                         f"bytes_before={dict(zip(arms, (r['bytes'] for r in original)))}, "
                         f"last_bytes={dict(zip(arms, (r['bytes'] for r in rows)))}, last_k={len(keep)}")
    coordinates = [slots[i][:4] for i in removed]
    for row, before in zip(rows, original, strict=True):
        row.update(k_before_trim=before["k"], bytes_before_trim=before["bytes"],
                   trimmed_blocks=coordinates, trimmed_ages=[before["ages"][i] for i in removed])
    return rows


def plan_rows(frame, candidates, ids, ages, resets, lookup, same_tensor, seed, layers=BUDGETS):
    """Plan the actual mixed, zero-age and pressure scoring inputs."""
    rows, counts = [], Counter()
    zero_rows = []
    first_mismatch = None
    table_offsets = {}
    greedy = {r["layer"]: r for r in candidates if r["kind"] == "greedy"}

    def build(reference, kind, indices, stale=None, audit_original=False):
        nonlocal first_mismatch
        slots, row_ages = [], []
        for i in indices:
            src, row_id, bh, bw, v1_energy, v1_size = reference["slots"][i]
            if row_id >= len(ids) or ids[row_id][0] != src:
                raise ValueError(f"v1 source route mismatch at {row_key(reference)} row={row_id} src={src}")
            source = ids[row_id]
            age = int(ages[source][bh, bw]) if stale is None else AGE_CAP * (i in stale)
            fallback = resets.get(f"{source[0]}:{source[1]}") if stale is None or age > 0 else None
            if fallback:
                if audit_original:
                    counts[fallback] += 1
                age = 0
            content = lookup(row_id, bh, bw, age)
            if content is None:
                if audit_original:
                    counts["fallback_missing_history"] += 1
                age = 0
                content = lookup(row_id, bh, bw, age)
            energy, size = content[:2]
            if audit_original:
                counts["slot_count"] += 1
            if audit_original and age == 0:
                ref_energy, ref_size = same_tensor(row_id, bh, bw)
                counts["zero_age_checked"] += 1
                if size == ref_size and math.isclose(energy, ref_energy, rel_tol=0.0, abs_tol=ZERO_AGE_ENERGY_TOL):
                    counts["zero_age_matches"] += 1
                elif first_mismatch is None:
                    first_mismatch = dict(key=row_key(reference), kind=kind, tile=(src, row_id, bh, bw),
                                          energy=energy, reference_energy=ref_energy,
                                          bytes=size, reference_bytes=ref_size)
                # Count equivalent table entries once, including aliases from pressure rows.
                table_offsets[src, row_id, bh, bw, v1_energy, v1_size] = (energy - v1_energy, v1_size - size)
            slots.append([src, row_id, bh, bw, energy, size])
            row_ages.append(age)
        return dict(frame=frame, layer=reference["layer"], kind=kind,
                    **block_stats(slots, row_ages, BUDGETS[reference["layer"]]))

    # Audit the original mixed and pressure inputs to retain the existing check samples.
    for reference in candidates:
        if reference["layer"] not in layers:
            continue
        indices = range(reference["k"])
        kind = reference["kind"]
        mixed = build(reference, kind, indices, audit_original=True)
        zero = build(reference, kind, indices, stale=set())
        mixed, zero = trim_rows(reference, [mixed, zero])
        rows.append(mixed)
        zero_rows.append(zero)

    rng = np.random.default_rng(seed + frame)
    for layer in PRESSURE:
        reference = greedy[layer]
        order = rng.permutation(reference["k"]).tolist()
        # Preserve the full-run RNG order when just one pressure layer is selected.
        if layer not in layers:
            continue

        def pressure_rows(indices, audit_original=False):
            kept = set(indices)
            kept_order = [i for i in order if i in kept]
            return [build(reference, pressure_kind(dose), indices,
                          stale=set(kept_order[:pressure_count(len(indices), dose)]),
                          audit_original=audit_original) for dose in DOSES]

        original = pressure_rows(range(reference["k"]), audit_original=True)
        rows.extend(trim_rows(reference, original, rebuild=pressure_rows))
    return rows, zero_rows, counts, first_mismatch, table_offsets


def log_v1_table_offsets(frame, offsets):
    energies, sizes = zip(*offsets.values()) if offsets else ((), ())
    p95_energy = float(np.percentile(np.abs(energies), 95)) if offsets else None
    p95_bytes = float(np.percentile(np.abs(sizes), 95)) if offsets else None
    stats = dict(frame=frame, samples=len(offsets), median_energy=median(energies) if offsets else None,
                 p95_abs_delta_energy=p95_energy, median_bytes=median(sizes) if offsets else None,
                 p95_abs_delta_bytes=p95_bytes)
    LOG.info("frame=%d v1_table_offset_samples=%d median_energy=%s p95|delta_energy|=%s "
             "median_bytes=%s p95|delta_bytes|=%s",
             frame, len(offsets), stats["median_energy"], p95_energy, stats["median_bytes"], p95_bytes)
    # Compare relative energy to the absolute stored energy, including zero-energy entries.
    outliers = [(entry, delta) for entry, delta in offsets.items()
                if abs(delta[0]) > V1_TABLE_P95_WARN_MULTIPLIER * p95_energy
                or abs(delta[1]) > V1_TABLE_P95_WARN_MULTIPLIER * p95_bytes
                or abs(delta[0]) > V1_TABLE_REL_ENERGY_WARN * abs(entry[4])]
    if outliers:
        LOG.warning("frame=%d v1 table offset: %d/%d exceed %dx p95 or relative energy %g; first=%s",
                    frame, len(outliers), len(offsets), V1_TABLE_P95_WARN_MULTIPLIER,
                    V1_TABLE_REL_ENERGY_WARN, outliers[0])
    return stats


def fresh_rows(frame, ids, ages, lookup, history_feature, layers=BUDGETS):
    eligible = []
    for row_id, (src, source) in enumerate(ids[1:], 1):
        for bh, bw in np.argwhere(ages[src, source] == 0).tolist():
            sy, sx = tile_slice(bh, bw)
            core = history_feature[row_id, sy, sx, :-3]
            eligible.append((float(np.abs(core).mean()), src, row_id, bh, bw))
    eligible.sort(key=lambda item: -item[0])
    rows = []
    for layer in layers:
        budget = BUDGETS[layer]
        slots, used = [], 0
        for _, src, row_id, bh, bw in eligible:
            if budget - used < HEADER:
                break
            energy, size, _ = lookup(row_id, bh, bw, 0)
            if used + size <= budget:
                slots.append([src, row_id, bh, bw, energy, size])
                used += size
        rows.append(dict(frame=frame, layer=layer, kind="fresh_only", slots=slots,
                         ages=[0] * len(slots), bytes=used, k=len(slots), valid=True, stale_ratio=0.0))
    return rows


class FeatureReady(Exception):
    """Stop the encoding pass at the registered pre-fusion hook."""


class Detector:
    def __init__(self, args, counters):
        for directory in ("/home/ubuntu", "/home/ubuntu/code"):
            if Path(directory).is_dir() and directory not in sys.path:
                sys.path.insert(0, directory)
        import torch
        import opencood.hypes_yaml.yaml_utils as yu
        import opencood.utils.airv2x_utils as au
        from opencood.data_utils.datasets import build_dataset
        from opencood.tools import train_utils

        self.torch, self.au, self.counters = torch, au, counters
        self.device = torch.device("cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("frozen AirV2X inference requires CUDA")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        cfg = yu.load_yaml(str(args.config))
        cfg["root_dir"] = cfg["validate_dir"] = str(args.data)
        self.dataset = build_dataset(cfg, visualize=False, train=False)
        if tuple(self.dataset.agent_order) != tuple(name for name, _, _ in TYPES):
            raise ValueError(f"unexpected source branch order: {self.dataset.agent_order}")
        model = train_utils.create_model(cfg)
        state = torch.load(args.weights, map_location="cpu")
        state = state.get("model_state_dict", state)
        normalized = {k.removeprefix("module."): v for k, v in state.items()}
        if len(normalized) != len(state):
            raise ValueError("checkpoint keys collide after stripping module prefix")
        model.load_state_dict(normalized, strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

        try:
            bm = importlib.import_module("v2xvit_age_v6")
        except ModuleNotFoundError as exc:
            if exc.name != "v2xvit_age_v6":
                raise
            bm = None
            LOG.warning("v2xvit_age_v6 unavailable: %s", exc)
        self.block_bytes = getattr(bm, "block_bytes", None)
        if not callable(self.block_bytes):
            self.block_bytes = None
            self.counters["local_codec_sessions"] += 1
            LOG.warning("local byte codec: relative cutoff, symmetric INT8, zlib(6), 8 B header")
        self.codec = "local_zlib6_int8" if self.block_bytes is None else "v2xvit_age_v6.block_bytes"
        required = ("install", "set_quant", "clear_quant", "set_blocks", "clear_blocks")
        self.mask_backend = bm if all(callable(getattr(bm, name, None)) for name in required) else None
        if self.mask_backend is not None:
            self.mask_backend.install()
            self.fusion_backend = "v2xvit_age_v6"
        else:
            from opencood.models.v2xvit_modules.v2xvit_basic import V2XTEncoder

            self.attention = [attention for module in self.model.fusion_net.modules()
                              if isinstance(module, V2XTEncoder) for attention, _ in module.layers]
            if not self.attention:
                raise RuntimeError("could not locate the V2XViT attention layers for local block masking")
            self.fusion_backend = "local_attention_mask"
            counters["local_fusion_sessions"] += 1
            LOG.warning("using local block quantization and attention masking")

    @contextmanager
    def block_mask(self, keep):
        bm = self.mask_backend
        if bm is not None:
            bm.set_quant(tau=TAU, bits=BITS)
            bm.set_blocks(keep)
            try:
                yield
            finally:
                bm.clear_blocks()
                bm.clear_quant()
            return

        touched = set()

        def mask_attention(module, args, kwargs):
            mask = kwargs["mask"]
            cells = keep.permute(0, 2, 3, 1).unsqueeze(3).to(mask)
            if cells.shape != mask.shape:
                raise RuntimeError(f"block mask shape {cells.shape} differs from attention mask {mask.shape}")
            touched.add(module)
            return args, {**kwargs, "mask": mask * cells}

        hooks = [layer.register_forward_pre_hook(mask_attention, with_kwargs=True) for layer in self.attention]
        try:
            yield
            if len(touched) != len(self.attention):
                raise RuntimeError("local block mask did not reach every V2XViT attention layer")
        finally:
            for hook in hooks:
                hook.remove()

    def move(self, value):
        if self.torch.is_tensor(value):
            return value.to(self.device)
        if isinstance(value, dict):
            return {key: self.move(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.move(item) for item in value)
        return value

    def encode(self, frame, seed):
        torch = self.torch
        random.seed(seed + frame)
        np.random.seed((seed + frame) % (2**32))
        torch.manual_seed(seed + frame)
        select, groups = self.au.get_smallest_k_indices, []

        def capture_selection(distances, limit):
            slots, ids = select(distances, limit)
            physical_ids = tuple(map(str, ids))
            if physical_ids != tuple(str(distances[i][0]) for i in slots):
                raise ValueError(f"frame {frame}: retained indices and IDs disagree")
            if physical_ids:
                groups.append(physical_ids)
            return slots, ids

        with patch.object(self.au, "get_smallest_k_indices", new=capture_selection):
            sample = self.dataset[frame]
        ego = sample["ego"]
        present = [(abbr, src, int(ego[f"num_{abbr}"])) for _, abbr, src in TYPES
                   if int(ego[f"num_{abbr}"]) > 0]
        if [len(g) for g in groups] != [count for _, _, count in present]:
            raise ValueError(f"frame {frame}: source IDs disagree with branch counts")
        ids = [(src, source) for (_, src, _), group in zip(present, groups) for source in group]
        if not ids or ids[0][0] != "V" or len(set(ids)) != len(ids):
            raise ValueError(f"frame {frame}: missing ego or duplicate source IDs")
        for abbr, _, count in present:
            voxels = ego[f"processed_lidar_features_{abbr}_list"]
            if len(voxels) != count:
                raise ValueError(f"frame {frame}: {abbr} voxel-list length mismatch")
            for block in voxels:
                coords = np.asarray(block["voxel_coords"])
                n = len(coords)
                if (coords.shape != (n, 3) or block["voxel_features"].shape != (n, 32, 4)
                        or block["voxel_num_points"].shape != (n,)
                        or np.any(coords < 0) or np.any(coords >= (1, 200, 704))):
                    raise ValueError(f"frame {frame}: {abbr} voxel grid mismatch")
        batch = self.dataset.collate_batch_test([sample])
        batch["ego"] = self.move(batch["ego"])
        captured = []

        def capture_feature(module, inputs, kwargs):
            bound = inspect.signature(module.forward).bind(*inputs, **kwargs)
            x, mask, scm = bound.arguments.values()
            captured.extend((x.detach(), mask.detach(), scm.detach()))
            raise FeatureReady

        hook = self.model.fusion_net.register_forward_pre_hook(capture_feature, with_kwargs=True)
        try:
            with torch.inference_mode():
                self.model(batch["ego"])
        except FeatureReady:
            pass
        finally:
            hook.remove()
        if len(captured) != 3:
            raise RuntimeError(f"frame {frame}: fusion hook was not reached")
        x, mask, scm = captured
        n = len(ids)
        if (x.ndim != 5 or x.shape[0] != 1 or x.shape[1] < n or tuple(x.shape[2:4]) != GRID
                or x.shape[-1] <= 3 or mask.shape != x.shape[:2]
                or not bool(mask[0, :n].all()) or bool(mask[0, n:].any())
                or int(batch["ego"]["record_len"][0]) != n):
            raise ValueError(f"frame {frame}: inconsistent fusion layout {x.shape}, {mask.shape}, ids={ids}")
        features = x[0].float().cpu().numpy()
        if not np.isfinite(features).all():
            raise ValueError(f"frame {frame}: nonfinite pre-fusion features")
        return (ego["scenario_index"], ids, features), (batch, mask, scm)

    def tile_bytes(self, tile):
        if self.block_bytes is None:
            return local_block_bytes(tile)
        return int(self.block_bytes(self.torch.from_numpy(tile.copy()), tau=TAU, bits=BITS, header_bytes=HEADER))

    def zero_age_reference(self, features):
        """Recompute from the current compact row without consulting history or its cache."""
        @cache
        def get(row_id, bh, bw):
            h, w = bh * TILE, bw * TILE
            tile = features[row_id, h:h + TILE, w:w + TILE, :-3]
            return float(np.abs(tile).mean()), self.tile_bytes(tile)

        return get

    def lookup(self, frame, history):
        current_scene, ids, _ = history[frame]
        cache = {}

        def get(row_id, bh, bw, age):
            key = row_id, bh, bw, age
            if key in cache:
                return cache[key]
            historical = history.get(frame - age)
            source = ids[row_id]
            if historical is None or historical[0] != current_scene or source not in historical[1]:
                cache[key] = None
                return None
            _, old_ids, old = historical
            sy, sx = tile_slice(bh, bw)
            tile = old[old_ids.index(source), sy, sx, :-3]
            size = self.tile_bytes(tile)
            if size < HEADER:
                raise ValueError(f"frame {frame}: impossible encoded byte size {size} for {key}")
            content = tile if self.mask_backend is not None else decode_block(tile)
            cache[key] = (float(np.abs(tile).mean()), size, content)
            return cache[key]

        return get

    def score(self, arms, features, current, lookup, deadline, batch_size, *, compare=False):
        torch = self.torch
        batch, mask, scm = current
        gt, gt_pack = None, None
        unique, groups = {}, {}
        for arm, rows in enumerate(arms):
            for row in rows:
                key = tuple(sorted((s[1], s[2], s[3], age)
                                   for s, age in zip(row["slots"], row["ages"], strict=True) if s[5]))
                if key not in unique:
                    unique[key] = []
                    groups.setdefault((row["frame"], row["layer"], arm), []).append((key, unique[key]))
                # Identical inputs share a score, including aliases in other layers or arms.
                unique[key].append(row)
        self.counters["reused_forwards"] += sum(map(len, arms)) - len(unique)
        self.counters["batch1_equivalent_forwards"] += len(unique)

        def score_result(result, stats, frame):
            nonlocal gt, gt_pack
            pred, scores, reference = result[0], result[1], result[4]
            reference = reference.detach().cpu().numpy()
            if gt is None:
                gt = reference
                gt_pack = pack_boxes(reference)
                self.counters["gt_boxes"] += len(reference)
            elif not np.array_equal(gt, reference):
                raise ValueError(f"GT changed within frame {frame}")
            if pred is None or pred.numel() == 0:
                if scores is not None and scores.numel():
                    raise ValueError("empty prediction with nonempty scores")
                stats["empty_predictions"] += 1
                return 0.0
            if scores is None:
                raise ValueError("prediction boxes have no confidence scores")
            stats["predicted_boxes"] += len(pred)
            return round(soft_f1(pred.detach().cpu().numpy(), scores.detach().cpu().numpy(), gt_pack), 5)

        def forward(group, counter):
            deadline()
            n = len(group)
            frame = group[0][1][0]["frame"]
            assembled = np.zeros((n, *features.shape), dtype=features.dtype)
            assembled[:, 0] = features[0]
            assembled[..., -3:] = features[..., -3:]
            keep = np.zeros(assembled.shape[:-1], dtype=bool)
            keep[:, 0] = True
            for i, (tiles, _) in enumerate(group):
                for row_id, bh, bw, age in tiles:
                    sy, sx = tile_slice(bh, bw)
                    assembled[i, row_id, sy, sx, :-3] = lookup(row_id, bh, bw, age)[2]
                    keep[i, row_id, sy, sx] = True
            with torch.inference_mode():
                x = torch.from_numpy(assembled).to(self.device)
                keep = torch.from_numpy(keep).to(self.device)
                batched_mask, batched_scm = mask.repeat(n, 1), scm.repeat(n, 1, 1, 1)
                with self.block_mask(keep), torch.autocast("cuda", dtype=torch.float16):
                    self.counters[counter] += 1
                    fused = self.model.fusion_net(x, batched_mask, batched_scm)
                fused = fused.permute(0, 3, 1, 2).contiguous().float()
                out = {"psm": self.model.cls_head(fused), "rm": self.model.reg_head(fused)}
                if getattr(self.model, "obj_head", None) is not None:
                    out["obj"] = self.model.obj_head(fused)
                stats = Counter()
                scores = []
                for i in range(n):
                    output = {"ego": {k: v[i:i+1] for k, v in out.items()}}
                    scores.append(score_result(self.dataset.post_process(batch, output), stats, frame))
                return scores, stats

        def is_oom(exc):
            message = str(exc).lower()
            return isinstance(exc, torch.cuda.OutOfMemoryError) or ("cuda" in message and "out of memory" in message)

        def multi(group):
            try:
                return forward(group, "forwards")
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
            return None

        def single(job, counter):
            try:
                return forward([job], counter)
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
            self.counters["oom_single_retries"] += 1
            LOG.warning("frame %s: CUDA OOM at batch=1, clearing cache and retrying", job[1][0]["frame"])
            torch.cuda.empty_cache()
            try:
                return forward([job], counter)
            except RuntimeError as exc:
                if is_oom(exc):
                    self.counters["oom_single_failures"] += 1
                raise

        max_delta = 0.0
        scored, frame_stats, reference_stats = [], Counter(), Counter()
        for jobs in groups.values():
            offset = 0
            while offset < len(jobs):
                group = jobs[offset:offset + batch_size]
                n = len(group)
                result = single(group[0], "forwards") if n == 1 else multi(group)
                if result is None:
                    batch_size = (n + 1) // 2
                    self.counters["batch_fallbacks"] += 1
                    LOG.warning("frame %s: CUDA OOM, batch=%d -> %d", group[0][1][0]["frame"], n, batch_size)
                    torch.cuda.empty_cache()
                    continue
                scores, stats = result
                offset += n
                frame_stats.update(stats)
                references = scores
                if compare and n > 1:
                    references = []
                    for job in group:
                        ref_scores, ref_stats = single(job, "batch_reference_forwards")
                        references.extend(ref_scores)
                        reference_stats.update(ref_stats)
                    # Compare the same five-decimal scores stored in the JSON.
                    delta = max(round(abs(a - b), 5) for a, b in zip(scores, references, strict=True))
                    max_delta = max(max_delta, delta)
                    if delta > SOFT_F1_BATCH_TOL:
                        LOG.error("frame %s: batch=%d soft_f1 delta %.5f exceeds %.5f, falling back to batch=1",
                                  group[0][1][0]["frame"], n, delta, SOFT_F1_BATCH_TOL)
                        batch_size = 1
                else:
                    reference_stats.update(stats)
                scored.extend(zip(group, scores, references, strict=True))
        failed = max_delta > SOFT_F1_BATCH_TOL
        for (_, aliases), score, reference in scored:
            for row in aliases:
                row["soft_f1"] = reference if failed else score
        self.counters.update(reference_stats if failed else frame_stats)
        return batch_size, max_delta


def pack_boxes(boxes):
    from shapely.geometry import Polygon

    if boxes.ndim != 3 or boxes.shape[1:] != (8, 3) or not np.isfinite(boxes).all():
        raise ValueError(f"invalid corner tensors: {boxes.shape}")
    polys = [Polygon(box[:4, :2]) for box in boxes]
    polys = [p if p.is_valid else p.convex_hull for p in polys]
    bounds = np.asarray([p.bounds for p in polys], float).reshape(-1, 4)
    return polys, bounds


def soft_f1(boxes, scores, gt):
    """Same score-weighted greedy IoU matching and denominator as s9_gen2.match."""
    scores = np.asarray(scores).reshape(-1)
    if len(scores) != len(boxes) or not np.isfinite(scores).all():
        raise ValueError("invalid prediction confidence array")
    predicted, _ = pack_boxes(boxes)
    gt, bounds = gt
    remaining = np.ones(len(gt), bool)
    weighted = 0.0
    for i in np.argsort(-scores):
        poly = predicted[i]
        xs, ys = boxes[i, :, 0], boxes[i, :, 1]
        nearby = np.flatnonzero(remaining & (bounds[:, 0] <= xs.max()) & (bounds[:, 2] >= xs.min())
                                & (bounds[:, 1] <= ys.max()) & (bounds[:, 3] >= ys.min()))
        best, best_iou = None, 0.0
        for j in nearby:
            area = poly.intersection(gt[j]).area
            iou = area / (poly.area + gt[j].area - area) if area > 0 else 0.0
            if iou > best_iou:
                best, best_iou = j, iou
        if best_iou >= 0.5:
            weighted += float(scores[i]) * best_iou
            remaining[best] = False
    den = len(gt) + float(scores.sum())
    return 2 * weighted / den if den > 0 else 0.0


def source_hash_counts(rows, candidates, frames):
    reference = {}
    for frame in frames:
        for row in candidates[frame]:
            frame, layer, kind = row_key(row)
            digest = block_hash(row["slots"])
            reference[frame, layer, kind] = digest
            if kind == "greedy" and layer in PRESSURE:
                for dose in DOSES:
                    reference[frame, layer, pressure_kind(dose)] = digest
    # Reconstruct the original coordinates from the scoring input and deletion record.
    actual = {row_key(r): block_hash(r["slots"] + r["trimmed_blocks"]) for r in rows}
    matched = sum(actual.get(key) == digest for key, digest in reference.items())
    violations = len(rows) - len(actual) + len(actual.keys() | reference.keys()) - matched
    return matched, violations


def audit_scored_rows(rows, zero_rows, candidates, frames):
    matched, violations = source_hash_counts(rows, candidates, frames)
    source_checks = matched + violations
    actual = {row_key(r): r for r in rows}
    paired_keys = {row_key(r) for frame in frames for r in candidates[frame]}
    zero = {row_key(r): r for r in zero_rows}
    violations += len(zero_rows) - len(zero) + len(zero.keys() - paired_keys)
    for row in rows + zero_rows:
        cap = BUDGETS[row["layer"]]
        violations += (not row["slots"] or row["k"] != len(row["slots"]) or len(row["ages"]) != row["k"]
                       or not row["valid"] or any(s[5] < HEADER for s in row["slots"])
                       or row["bytes"] != sum(s[5] for s in row["slots"]) or row["bytes"] > cap
                       or row["bytes_remaining"] != cap - row["bytes"]
                       or row["k_before_trim"] != row["k"] + len(row["trimmed_blocks"])
                       or len(row["trimmed_ages"]) != len(row["trimmed_blocks"]))

    paired_matches, paired_over = 0, 0
    for key in paired_keys:
        a, b = actual.get(key), zero.get(key)
        paired_over += any(r["bytes"] > BUDGETS[key[1]] for r in (a, b) if r is not None)
        if a is None or b is None:
            continue
        paired_matches += a["k"] == b["k"] and block_hash(a["slots"]) == block_hash(b["slots"])
        violations += a["trimmed_blocks"] != b["trimmed_blocks"] or any(b["ages"])
    violations += len(paired_keys) - paired_matches

    pressure_matches = pressure_checks = 0
    for frame in frames:
        for candidate in candidates[frame]:
            layer = candidate["layer"]
            if candidate["kind"] != "greedy" or layer not in PRESSURE:
                continue
            pressure_checks += 1
            group = [actual.get((frame, layer, pressure_kind(dose))) for dose in DOSES]
            if all(r is not None for r in group):
                pressure_matches += len({(r["k"], block_hash(r["slots"])) for r in group}) == 1
    violations += pressure_checks - pressure_matches
    return dict(violations=violations, block_hash_matches=matched, block_hash_checks=source_checks,
                block_hash_agreement=matched / source_checks if source_checks else None,
                paired_block_hash_matches=paired_matches, paired_block_hash_checks=len(paired_keys),
                paired_block_hash_agreement=paired_matches / len(paired_keys) if paired_keys else None,
                paired_over_budget_after_trim=paired_over,
                pressure_shared_block_groups=pressure_matches, pressure_block_groups=pressure_checks)


def log_block_audit(audit, logger):
    logger.info("source_hashes=%d/%d scored_paired_hashes_and_k=%d/%d pressure_shared_block_groups=%d/%d "
                "paired_over_budget_after_trim=%d violations=%d",
                audit["block_hash_matches"], audit["block_hash_checks"],
                audit["paired_block_hash_matches"], audit["paired_block_hash_checks"],
                audit["pressure_shared_block_groups"], audit["pressure_block_groups"],
                audit["paired_over_budget_after_trim"], audit["violations"])


def trim_summary(rows, zero_rows):
    groups = {}
    for arm, table in (("mixed", rows), ("zero_age", zero_rows)):
        for row in table:
            by_kind = groups.setdefault(row["layer"], {}).setdefault(row["kind"], {})
            role = "pressure" if row["kind"].startswith("pressure_") else arm
            by_kind.setdefault(role, []).append(row)

    def distribution(group, slot_field, age_field):
        return dict(ages=dict(Counter(age for r in group for age in r[age_field])),
                    sources=dict(Counter(s[0] for r in group for s in r[slot_field])))

    def byte_range(values):
        return dict(min=min(values), median=median(values), max=max(values))

    for layer, kinds in groups.items():
        cap = BUDGETS[layer]
        for arms in kinds.values():
            for arm, group in arms.items():
                arms[arm] = dict(rows=len(group), trimmed_rows=sum(bool(r["trimmed_blocks"]) for r in group),
                                 k_before=dict(Counter(r["k_before_trim"] for r in group)),
                                 k_after=dict(Counter(r["k"] for r in group)),
                                 bytes_remaining_before=byte_range([cap - r["bytes_before_trim"] for r in group]),
                                 bytes_remaining_after=byte_range([r["bytes_remaining"] for r in group]),
                                 removed=distribution(group, "trimmed_blocks", "trimmed_ages"),
                                 kept=distribution(group, "slots", "ages"))
    return groups


def row_counts(rows, paired_count):
    return dict(paired_rows=paired_count, pressure_rows=len(rows) - paired_count,
                valid_rows=sum(r["valid"] for r in rows),
                invalid_over_budget=sum(not r["valid"] and r["bytes"] > BUDGETS[r["layer"]] for r in rows))


def zero_age_audit(counts):
    checked, matched = counts["zero_age_checked"], counts["zero_age_matches"]
    return dict(zero_age_checked=checked, zero_age_matches=matched,
                zero_age_match_rate=matched / checked if checked else None)


def block_delta(reference, other):
    if reference.shape != other.shape:
        raise ValueError(f"cannot compare block shapes {reference.shape} and {other.shape}")
    a, b = reference.flatten().astype(np.float64), other.flatten().astype(np.float64)
    delta = np.abs(a - b)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                pearson=float(np.dot(a, b) / norm) if norm else None)


def probe_zero_age(args):
    """Compare the failing v1 tile with the production pre-hook on one input batch."""
    frame, row, bh, bw = 40, 3, 2, 2
    src = "R"
    sy, sx = tile_slice(bh, bw)
    candidates = load_candidates(read_json(args.v1), [frame])[frame]
    greedy = next(r for r in candidates if (r["layer"], r["kind"]) == ("20k", "greedy"))
    _, _, _, _, stored_energy, stored_bytes = next(s for s in greedy["slots"] if s[:4] == [src, row, bh, bw])
    detector = Detector(args, Counter())
    torch = detector.torch
    bm = importlib.import_module("v2xvit_age_v6")
    captures = []

    def capture(module, inputs, kwargs):
        x = next(iter(inspect.signature(module.forward).bind(*inputs, **kwargs).arguments.values()))
        tile = x[0, row, sy, sx, :-3]
        captures.append((dict(dtype=str(tile.dtype), shape=tuple(tile.shape), stride=tile.stride(),
                              grid_shape=tuple(x.shape)), tile.detach().float().cpu().numpy().copy()))

    hook = detector.model.fusion_net.register_forward_pre_hook(capture, with_kwargs=True)
    benchmark = torch.backends.cudnn.benchmark
    try:
        history, (batch, _, _) = detector.encode(frame, args.seed)
        torch.backends.cudnn.benchmark = True  # s9_gen2.py uses cuDNN benchmarking.
        bm.clear_blocks()
        bm.clear_quant()
        bm.clear_feat_override()
        with torch.inference_mode():
            detector.model(batch["ego"])
            v1_grid = bm.last_feat().detach().clone()
    finally:
        torch.backends.cudnn.benchmark = benchmark
        hook.remove()

    _, ids, grid = history
    if row >= len(ids) or ids[row][0] != src:
        raise ValueError(f"frame {frame}: expected {src} in compact row {row}, got {ids}")
    (new_layout, new_tile), (v1_hook_layout, v1_hook_tile) = captures
    ref = v1_grid[0, row, sy, sx, :-3]
    reference = ref.float().cpu().numpy()
    with torch.inference_mode():
        v1_energy = float(ref.abs().mean())
        v1_bytes = int(bm.block_bytes(ref, tau=TAU, bits=BITS))
    new_energy, new_bytes, _ = detector.lookup(frame, {frame: history})(row, bh, bw, 0)
    paths = dict(frame=frame, tile=(src, row, bh, bw), physical_source=ids[row],
                 stored=dict(energy=stored_energy, bytes=stored_bytes),
                 v1=dict(dtype=str(ref.dtype), shape=tuple(ref.shape), stride=ref.stride(),
                         grid_shape=tuple(v1_grid.shape), float32_sample=reference.ravel()[:12].tolist(),
                         energy=v1_energy, bytes=v1_bytes),
                 new=dict(**new_layout, float32_sample=new_tile.ravel()[:12].tolist(),
                          energy=new_energy, bytes=new_bytes, codec=detector.codec))
    print(json.dumps(paths, allow_nan=False))

    delta = block_delta(reference, new_tile)
    v1_hook_delta = block_delta(reference, v1_hook_tile)
    controls = [(row, bh - 1, bw), (row, bh + 1, bw), (row, bh, bw - 1), (row, bh, bw + 1)]
    controls.extend((r, bh, bw) for r in range(len(ids)) if r != row)
    other_pearson = {}
    for r, h, w in controls:
        ys, xs = tile_slice(h, w)
        tile = grid[r, ys, xs, :-3]
        if tile.shape == reference.shape:
            other_pearson[f"{r},{h},{w}"] = block_delta(reference, tile)["pearson"]
    q_v1, scale_v1 = encoded_block(reference)
    q_new, scale_new = encoded_block(new_tile)
    with torch.inference_mode():
        v1_cpu_bytes = bm.block_bytes(torch.from_numpy(reference.copy()), tau=TAU, bits=BITS, header_bytes=HEADER)
        v1_explicit_header_bytes = bm.block_bytes(ref, tau=TAU, bits=BITS, header_bytes=HEADER)
    energy_delta = abs(v1_energy - new_energy)
    comparisons = dict(delta=delta, v1_same_forward_pre_hook=dict(**v1_hook_layout, **v1_hook_delta),
                       neighboring_tile_or_other_row_pearson=other_pearson,
                       unrounded_energy_abs_delta=energy_delta,
                       unrounded_energy_rel_delta=energy_delta / v1_energy if v1_energy else None,
                       v1_replay_rounded_energy_delta=round(v1_energy, 6) - stored_energy,
                       v1_replay_bytes_delta=v1_bytes - stored_bytes,
                       v1_numpy_energy=float(np.abs(reference).mean()),
                       v1_bytes_on_new_codec_input=int(v1_cpu_bytes),
                       v1_bytes_with_explicit_header=int(v1_explicit_header_bytes),
                       local_int8=dict(unequal=int(np.count_nonzero(q_v1 != q_new)), elements=q_v1.size,
                                       v1_scale=scale_v1, new_scale=scale_new))
    print(json.dumps(comparisons, allow_nan=False))
    return 0


def run(args, path, smoke_path):
    started = time.monotonic()
    frames = list(range(args.start, args.start + (SMOKE_FRAMES if args.smoke else args.frames)))
    layers = list(args.layers)
    LOG.info("layers=%s", layers)
    v1_bytes = args.v1.read_bytes()
    v1_data = json.loads(v1_bytes)
    all_candidates = load_candidates(v1_data, frames)
    candidates = {frame: [row for row in group if row["layer"] in layers]
                  for frame, group in all_candidates.items()}
    v1_order = {row_key(row): index for index, row in enumerate(v1_data["rows"])}
    signature = dict(schema=4, trim_rule=TRIM_RULE, v1_sha256=hashlib.sha256(v1_bytes).hexdigest(), seed=args.seed,
                     config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                     weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                     data=str(args.data.resolve()), tau=TAU, bits=BITS, age_p=AGE_P, age_cap=AGE_CAP,
                     layers=layers, batch_cands=args.batch_cands)
    batch_size = args.batch_cands
    max_batch_delta = None
    if not args.smoke:
        try:
            smoke = read_json(smoke_path)["meta"]
        except FileNotFoundError:
            LOG.error("smoke gate missing: run --smoke --layers %s --batch-cands %d first, then rerun the full command",
                      ",".join(layers), args.batch_cands)
            LOG.error("expected smoke signature=%s", json.dumps(signature, sort_keys=True))
            return 2
        if (not smoke["complete"] or not matches_signature(smoke["signature"], signature) or not smoke["acceptance_pass"]
                or smoke["frames"] != frames[:SMOKE_FRAMES]):
            raise ValueError(f"run a successful matching --smoke first: {smoke_path}")
        batch_size = smoke["effective_batch_cands"]
        max_batch_delta = smoke["max_soft_f1_batch_delta"]
    previous = read_json(path) if path.exists() else None
    rate = args.gpu_yuan_per_hour
    meta = previous["meta"] if previous else {}
    if previous and (not matches_signature(meta["signature"], signature) or meta["tag"] != args.tag
                     or meta["target_frames"] != frames or meta["gpu_yuan_per_hour"] != rate):
        raise ValueError(f"checkpoint parameters differ: {path}")
    if previous:
        batch_size = min(batch_size, meta["effective_batch_cands"])
        max_batch_delta = meta["max_soft_f1_batch_delta"]
    rows = previous["rows"] if previous else []
    zero_rows = previous["zero_rows"] if previous else []
    done = meta.get("frames", [])
    if done != frames[:len(done)]:
        raise ValueError("checkpoint is not a prefix of the requested frames")
    saved_audit = audit_scored_rows(rows, zero_rows, candidates, done)
    if saved_audit["violations"]:
        raise ValueError(f"checkpoint block audit failed: {path}: {saved_audit}")
    if done == frames:
        LOG.info("all requested frames already recorded: %s secs=%.1f within_limit=%s acceptance_pass=%s",
                 path, meta["secs"], meta["within_limit"], meta["acceptance_pass"])
        return 0 if meta["acceptance_pass"] else 2
    ages = AgeField(args.seed, meta.get("age_state"))
    counters = Counter(meta.get("counts", {}))
    fresh = meta.get("fresh_only", [])
    offset_reports = meta.get("v1_table_offsets", [])
    previous_elapsed = meta.get("secs", 0.0)
    limit = min(35 * 60, 0.6 * 3600 / rate) if rate is not None else 35 * 60
    zero_age_failure = None

    def elapsed():
        return previous_elapsed + time.monotonic() - started

    def deadline():
        if time.monotonic() - started >= limit:
            raise TimeoutError(f"GPU session reached its {limit:.1f}s time/cost limit")

    def checkpoint():
        audit = audit_scored_rows(rows, zero_rows, candidates, done)
        paired = [r for r in rows if not r["kind"].startswith("pressure_")]
        stats = row_counts(rows, len(paired))
        # Keep the existing full-run gate on the original mixed and pressure inputs.
        over_before = sum(r["bytes_before_trim"] > BUDGETS[r["layer"]] for r in rows)
        paired_over = sum(r["bytes_before_trim"] > BUDGETS[r["layer"]] for r in paired)
        proportion = over_before / len(rows) if rows else 0.0
        paired_fraction = paired_over / len(paired) if paired else 0.0
        trimmed_paired = sum(bool(r["trimmed_blocks"]) for r in paired)
        trimmed_pressure = sum(bool(r["trimmed_blocks"]) for r in rows if r["kind"].startswith("pressure_"))
        fallbacks = {key: counters[key] for key in FALLBACK_KEYS}
        fallback_total = sum(fallbacks.values())
        slot_count = counters["slot_count"]
        fallback_fraction = fallback_total / slot_count if slot_count else 0.0
        zero_age = zero_age_failure or zero_age_audit(counters)
        match_rate = zero_age["zero_age_match_rate"]
        complete = done == frames
        secs = elapsed()
        batch_equivalence_pass = (args.batch_cands == 1 or
                                  (max_batch_delta is not None and max_batch_delta <= SOFT_F1_BATCH_TOL))
        accepted = (complete and audit["violations"] == 0 and fallback_fraction <= FALLBACK_LIMIT
                    and match_rate is not None and match_rate >= ZERO_AGE_MIN_MATCH
                    and (args.smoke or (len(paired) >= 4000 and max(proportion, paired_fraction) <= 0.10))
                    and batch_equivalence_pass)
        report = dict(tag=args.tag, fill="skip", tau=TAU, bits=BITS, seed=args.seed,
                      age_p=AGE_P, age_cap=AGE_CAP, age_3="3 or more, represented by frame t-3", frames=done,
                      rows=len(rows), **stats, **audit,
                      **fallbacks, fallback_total=fallback_total, slot_count=slot_count,
                      fallback_fraction=fallback_fraction,
                      fallback_limit=FALLBACK_LIMIT, **zero_age, zero_age_min_match=ZERO_AGE_MIN_MATCH,
                      v1_table_offsets=offset_reports, invalid_over_budget_before_trim=over_before,
                      invalid_over_budget_fraction=proportion, paired_over_budget_fraction=paired_fraction,
                      paired_over_budget=paired_over, target_frames=frames,
                      trimmed_paired=trimmed_paired, trimmed_pressure=trimmed_pressure,
                      trim_summary=trim_summary(rows, zero_rows),
                      shift="ns", fresh_only=fresh, counts=dict(counters),
                      effective_batch_cands=batch_size, batch_fallbacks=counters["batch_fallbacks"],
                      batch_equivalence_pass=batch_equivalence_pass, max_soft_f1_batch_delta=max_batch_delta,
                      signature=signature, age_state=ages.state(), complete=complete, within_limit=secs <= limit,
                      acceptance_pass=accepted, codec=detector.codec, secs=secs,
                      fusion_backend=detector.fusion_backend,
                      gpu_yuan_per_hour=rate, gpu_yuan_estimate=secs * rate / 3600 if rate else None,
                      over_budget_reason=("Fixed paired tiles exceed the cap after recoding their actual age content."
                                          if max(proportion, paired_fraction) > 0.10 else None))
        # The original v1 file appends its 40k rows after the other layers.
        # Preserve its relative row order for direct comparison and append pressure rows.
        ordered = sorted(rows, key=lambda r: (row_key(r) not in v1_order,
                                              v1_order.get(row_key(r), r["frame"])))
        write_json(path, {"meta": report, "rows": ordered,
                          "zero_rows": sorted(zero_rows, key=lambda r: v1_order[row_key(r)])})
        log_block_audit(audit, LOG)
        LOG.info("paired_block_hash_agreement=%s", audit["paired_block_hash_agreement"])
        LOG.info("batch=%d forwards=%d batch=1 forwards=%d (same unique inputs) reference_forwards=%d "
                 "effective_batch=%d batch_fallbacks=%d", args.batch_cands, counters["forwards"],
                 counters["batch1_equivalent_forwards"], counters["batch_reference_forwards"],
                 batch_size, counters["batch_fallbacks"])
        if max_batch_delta is not None:
            LOG.info("max|Δsoft_f1| vs batch=1 = %.5f (%s), batch_equivalence_pass=%s",
                     max_batch_delta, "this smoke" if args.smoke else "matching smoke", batch_equivalence_pass)
        LOG.info("checkpoint frames=%d %s invalid_over_budget_before_trim=%.2f%% paired_over_budget_before_trim=%d "
                 "(%.2f%%) trimmed_paired=%d trimmed_pressure=%d fallback=%s total=%d/%d (%.2f%%, limit=%.2f%%) "
                 "zero_age_match_rate=%s "
                 "complete=%s within_limit=%s acceptance_pass=%s secs=%.1f counts=%s",
                 len(done), stats, 100 * proportion, paired_over, 100 * paired_fraction,
                 trimmed_paired, trimmed_pressure, fallbacks, fallback_total, slot_count, 100 * fallback_fraction,
                 100 * FALLBACK_LIMIT, match_rate,
                 complete, report["within_limit"], accepted, secs, dict(counters))
        if report["over_budget_reason"]:
            LOG.warning("%s", report["over_budget_reason"])
        return accepted

    deadline()
    detector = Detector(args, counters)
    if meta and (detector.codec != meta["codec"] or detector.fusion_backend != meta["fusion_backend"]):
        raise ValueError("codec or fusion backend changed since the checkpoint")
    history = {}
    first = frames[len(done)]
    LOG.info("frames=%s..%s resume_after=%s session_limit=%.1fs previous_secs=%.1f codec=%s", frames[0], frames[-1],
             done[-1] if done else None, limit, previous_elapsed, detector.codec)
    committed_state, committed_counters = ages.state(), counters.copy()
    try:
        for frame in range(max(0, first - AGE_CAP), frames[-1] + 1):
            deadline()
            history[frame], current = detector.encode(frame, args.seed)
            history.pop(frame - AGE_CAP - 1, None)
            _, ids, features = history[frame]
            sources = [f"{src}:{source}" for src, source in ids[1:]]
            if not done or frame >= first:
                resets = ages.step(sources)
            if frame < first:
                del current
                continue
            # Use typed physical IDs for the age fields even when compact rows move.
            fields = {(src, source): ages.tables[f"{src}:{source}"] for src, source in ids[1:]}
            lookup = detector.lookup(frame, history)
            same_tensor = detector.zero_age_reference(features)
            jobs, zero_jobs, frame_counts, mismatch, offsets = plan_rows(
                frame, all_candidates[frame], ids, fields, resets, lookup, same_tensor, args.seed, layers,
            )
            offset_report = log_v1_table_offsets(frame, offsets)
            audit = zero_age_audit(counters + frame_counts)
            match_rate = audit["zero_age_match_rate"]
            if match_rate is None or match_rate < ZERO_AGE_MIN_MATCH:
                zero_age_failure = dict(**audit, zero_age_failed_frame=frame, zero_age_first_mismatch=mismatch)
                raise ValueError(f"zero-age same-tensor check failed at frame {frame}: "
                                 f"match_rate={match_rate}, minimum={ZERO_AGE_MIN_MATCH}, mismatch={mismatch}")
            if mismatch:
                LOG.warning("zero-age mismatch: %s", mismatch)
            controls = fresh_rows(frame, ids, fields, lookup, features, layers)
            compare = args.smoke and args.batch_cands > 1
            batch_size, frame_delta = detector.score((jobs, zero_jobs + controls), features, current, lookup,
                                                     deadline, batch_size, compare=compare)
            if compare:
                max_batch_delta = max(max_batch_delta or 0.0, frame_delta)
            del current
            for row in jobs:
                if row["trimmed_blocks"]:
                    LOG.info("trimmed %s k=%d->%d bytes=%d->%d remaining=%d removed=%s",
                             row_key(row), row["k_before_trim"], row["k"], row["bytes_before_trim"],
                             row["bytes"], row["bytes_remaining"], row["trimmed_blocks"])
            rows.extend(jobs)
            zero_rows.extend(zero_jobs)
            fresh.extend(controls)
            offset_reports.append(offset_report)
            counters.update(frame_counts)
            done.append(frame)
            committed_state, committed_counters = ages.state(), counters.copy()
            LOG.info("frame=%d rows_per_frame=%d seconds=%.1f", frame, len(jobs), elapsed())
            if len(done) % args.checkpoint_every == 0 and done != frames:
                checkpoint()
    except BaseException:
        # Roll back counters and age draws from the interrupted frame before saving.
        oom = {k: counters[k] for k in ("batch_fallbacks", "oom_single_retries", "oom_single_failures")}
        ages = AgeField(args.seed, committed_state)
        counters.clear()
        counters.update(committed_counters)
        counters.update({k: count - counters[k] for k, count in oom.items() if count > counters[k]})
        checkpoint()
        raise
    return 0 if checkpoint() else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=V1)
    parser.add_argument("--data", type=Path, default=Path("/home/ubuntu/val"))
    parser.add_argument("--config", type=Path, default=Path("/home/ubuntu/ckpt/v2xvit/config.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("/home/ubuntu/ckpt/v2xvit/best.pth"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/ckpt/s9v3"))
    parser.add_argument("--tag", default="s9_age")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--start", type=int, default=DEFAULT_START)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--layers", type=parse_layers, default=tuple(BUDGETS),
                        help=f"comma-separated budgets (default: {','.join(BUDGETS)})")
    parser.add_argument("--batch-cands", "--chunk", type=int, default=4,
                        help="maximum candidates per fusion forward (default: %(default)s, 1 disables batching)")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--gpu-yuan-per-hour", type=float, help="actual GPU billing rate, required for full run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="generate real labels for three frames from --start")
    mode.add_argument("--probe-zero-age", action="store_true", help="compare the frame 40 tile without writing results")
    args = parser.parse_args()
    rate = args.gpu_yuan_per_hour
    if args.batch_cands < 1 or args.checkpoint_every < 1 or args.seed < 0:
        parser.error("batch-cands and checkpoint interval must be positive and seed nonnegative")
    if args.start < 0 or args.frames < SMOKE_FRAMES:
        parser.error(f"--start must be nonnegative and --frames must be at least {SMOKE_FRAMES}")
    if args.probe_zero_age:
        return probe_zero_age(args)
    if (rate is None and not args.smoke) or (rate is not None and (not math.isfinite(rate) or rate <= 0)):
        parser.error("provide a positive --gpu-yuan-per-hour for the full run")
    if not args.tag or Path(args.tag).name != args.tag:
        parser.error("tag must be a single filename component")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = args.out_dir / f"{args.tag}_smoke.json"
    path = smoke_path if args.smoke else args.out_dir / f"{args.tag}.json"
    configure_log(path.with_suffix(".log"), LOG)
    try:
        return run(args, path, smoke_path)
    except BaseException:
        LOG.exception("generation interrupted")
        raise


if __name__ == "__main__":
    sys.exit(main())

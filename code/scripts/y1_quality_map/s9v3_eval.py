#!/usr/bin/env python3
"""Evaluate PIJWM 2.2.5 on CPU with out-of-fold predictions and frame bootstrap.

The zero-age models train on the rescored zero-age subsets and score the
mixed table with ages masked. Every capture comparison uses the same mixed
labels and greedy reference. Stale-byte strata compare within (frame, layer).
"""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from torch import nn

import s9v2_eval as v2
from s9_age_gen import (AGE_CAP, BUDGETS, DEFAULT_FRAMES, DEFAULT_START, DOSES, PRESSURE,
                        SMOKE_FRAMES, V1, ZERO_AGE_MIN_MATCH, atomic_write, audit_scored_rows,
                        configure_log, load_candidates, log_block_audit, pressure_count, pressure_kind,
                        read_json, row_counts, row_key, stale_ratio, write_json)


LOG = logging.getLogger("s9v3_eval")
ARMS = ("age", "zero", "shuffle")
MODELS = ("sn", "gb")
UNCOMPENSATABLE = "D"
STALE_BINS = ("0", "(0,0.25]", "(0.25,0.5]", "(0.5,0.75]", "(0.75,1]")


def validate_row(row):
    slots, ages = row["slots"], row["ages"]
    if (len(slots) != len(ages) or row["k"] != len(slots)
            or (not slots and row["kind"] != "fresh_only")
            or any(type(a) is not int or not 0 <= a <= AGE_CAP for a in ages)
            or any(len(s) != 6 or s[0] not in v2.SRC for s in slots)
            or not math.isfinite(row["soft_f1"]) or not 0 <= row["soft_f1"] <= 1
            or row["bytes"] != sum(s[5] for s in slots)
            or not math.isclose(row["stale_ratio"], stale_ratio(slots, ages), rel_tol=0.0, abs_tol=1e-12)
            or (slots and row["kind"] != "fresh_only"
                and not math.isclose(row["stale_block_fraction"], sum(a > 0 for a in ages) / len(slots),
                                     rel_tol=0.0, abs_tol=1e-12))
            or row["valid"] != (row["bytes"] <= BUDGETS[row["layer"]] and all(s[5] > 0 for s in slots))):
        raise ValueError(f"invalid scored row {row_key(row)}")


def prepare(data, v1_data, args):
    meta, all_rows = data["meta"], data["rows"]
    frames = meta["frames"][:SMOKE_FRAMES] if args.smoke else meta["frames"]
    if not meta.get("complete") or meta["rows"] != len(all_rows):
        raise ValueError("generation must be complete with an intact row count")
    if "zero_rows" not in data:
        raise ValueError("generation must include the rescored zero-age rows")
    expected = list(range(args.start, args.start + (SMOKE_FRAMES if args.smoke else args.frames)))
    if frames != expected:
        raise ValueError(f"expected frames {expected[0]}–{expected[-1]}, got {frames}")
    frame_set = set(frames)
    all_rows = [r for r in all_rows if r["frame"] in frame_set]
    zero_rows = [r for r in data["zero_rows"] if r["frame"] in frame_set]
    for row in all_rows + zero_rows:
        validate_row(row)
    observed = {r["layer"] for r in all_rows}
    layers = [layer for layer in BUDGETS if layer in observed]
    declared = meta.get("signature", {}).get("layers")
    if declared is not None and set(declared) != observed:
        raise ValueError(f"scored layers {layers} differ from generation signature {declared}")
    LOG.info("layers=%s", layers)
    candidates = load_candidates(v1_data, frames, layers)
    audit = audit_scored_rows(all_rows, zero_rows, candidates, frames)
    log_block_audit(audit, LOG)
    if audit["violations"]:
        raise ValueError(f"scored block audit failed: {audit}")
    zero = {row_key(r): r for r in zero_rows}
    rows = [r for r in all_rows if row_key(r) in zero]
    if not rows or {r["frame"] for r in rows} != frame_set:
        raise ValueError("at least one frame has no feasible paired candidates")
    if meta["violations"]:
        raise ValueError(f"generation reports {meta['violations']} implementation violations")
    if meta.get("zero_age_match_rate") is None or meta["zero_age_match_rate"] < ZERO_AGE_MIN_MATCH:
        raise ValueError("generation must pass the zero-age v1 numeric check")
    LOG.info("frame count=%d %s OOF rows=%d", len(frames), row_counts(all_rows, len(rows)), len(rows))
    return frames, rows, [zero[row_key(r)] for r in rows], all_rows, audit


def age_map(rows, seed):
    """Shuffle one age per unique tile within frame and share it across candidates."""
    grids = {}
    for row in rows:
        grid = grids.setdefault(row["frame"], {})
        for slot, age in zip(row["slots"], row["ages"], strict=True):
            key = tuple(slot[:4])
            if grid.setdefault(key, age) != age:
                raise ValueError(f"age varies between candidates at frame {row['frame']} tile={key}")
    rng = np.random.default_rng(seed)
    return {frame: dict(zip(keys, rng.permutation([grids[frame][k] for k in keys]).tolist()))
            for frame in sorted(grids) for keys in [sorted(grids[frame])]}


def features(rows, frames, age_override=None, zero=False):
    kmax = max(1, min(128, max(r["k"] for r in rows)))
    base, mask, sets = v2.block_feats(rows, frames, kmax=kmax)
    tile_ages = np.zeros((*mask.shape, 2), np.float32)
    gb = []
    for i, row in enumerate(rows):
        slots = row["slots"]
        if zero:
            ages = [0] * len(slots)
        elif age_override is None:
            ages = row["ages"]
        else:
            ages = [age_override[row["frame"]][tuple(s[:4])] for s in slots]
        ordered = sorted(zip(slots, ages, strict=True), key=lambda x: -x[0][4])
        for j, (slot, age) in enumerate(ordered[:kmax]):
            tile_ages[i, j] = age / AGE_CAP, age / AGE_CAP * (slot[0] == UNCOMPENSATABLE)
        rates = np.asarray(ages, float) / AGE_CAP
        uncom = rates * np.asarray([s[0] == UNCOMPENSATABLE for s in slots], bool)
        gb.append(v2.gbdt_feats(row) + ([float(rates.mean()), float(uncom.mean())] if slots else [0.0, 0.0]))
    blocks = torch.cat((base, torch.from_numpy(tile_ages)), dim=2)
    return (blocks, mask, sets), np.asarray(gb)


class AgeSetNet(v2.SetNet):
    def __init__(self):
        super().__init__()
        self.blk[0] = nn.Linear(10, self.blk[0].out_features)

    def forward(self, x, mask, sets):
        # The v2 attention/max pooling needs a defined value for an empty set.
        z = self.blk(x)
        mm = mask.unsqueeze(-1)
        mean = (z * mm).sum(1) / mm.sum(1).clamp(min=1.0)
        mx = z.masked_fill(mm == 0, -1e9).max(1).values
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        weights = torch.softmax(self.att(z).masked_fill(mm == 0, -1e9), dim=1) * mm
        return self.head(torch.cat([mean, mx, (z * weights).sum(1), sets], 1)).squeeze(-1)


def fit_setnet(inputs, y, fidx, train, seed, epochs):
    """One full-fold v2 loss per epoch, accumulating gradients by frame groups."""
    torch.manual_seed(seed)
    net = AgeSetNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    groups = []
    labels = torch.from_numpy(y)
    train_frames = np.unique(fidx[train])
    for start in range(0, len(train_frames), 8):
        ids = np.flatnonzero(train & np.isin(fidx, train_frames[start:start + 8]))
        parts = []
        for f in np.unique(fidx[ids]):
            indices = np.flatnonzero(fidx[ids] == f)
            i, j = np.triu_indices(len(indices), k=1)
            i, j = indices[i], indices[j]
            diff = y[ids[i]] - y[ids[j]]
            keep = np.abs(diff) > 1e-6
            parts.append(np.stack([i[keep], j[keep], np.sign(diff[keep])]))
        pairs = np.concatenate(parts, axis=1)
        groups.append((tuple(x[ids] for x in inputs), labels[ids],
                       pairs[0].astype(np.int64), pairs[1].astype(np.int64), torch.from_numpy(pairs[2].astype(np.float32))))
    n_pairs = sum(len(part[2]) for part in groups)
    n_rows = int(train.sum())
    for _ in range(epochs):
        optimizer.zero_grad()
        for x, target, left, right, sign in groups:
            prediction = net(*x)
            loss = 0.1 * ((prediction - target) ** 2).sum() / n_rows
            if len(left):
                loss = loss + torch.clamp(0.02 - sign * (prediction[left] - prediction[right]), min=0).sum() / n_pairs
            loss.backward()
        optimizer.step()
    return net.eval()


def out_of_fold(rows, zero_rows, frames, args, path, signature):
    fidx = np.asarray([row["frame"] for row in rows])
    y = np.asarray([row["soft_f1"] for row in rows], np.float32)
    zero_y = np.asarray([row["soft_f1"] for row in zero_rows], np.float32)
    folds = np.array_split(frames, 3 if args.smoke else 5)
    if any(len(fold) != 40 for fold in folds):
        LOG.warning("fold sizes=%s; %s", [len(fold) for fold in folds],
                    "smoke diagnostics only" if args.smoke else "five contiguous folds for the requested frame count")
    predictions = {f"{arm}_{model}": np.full(len(rows), np.nan) for arm in ARMS for model in MODELS}
    done = np.zeros((len(ARMS), len(folds)), bool)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != signature:
                raise ValueError(f"evaluation checkpoint differs: {path}")
            done = saved["done"]
            predictions = {key: saved[key] for key in predictions}
        LOG.info("resuming %d completed arm/fold fits", done.sum())

    shuffled = age_map(rows, args.seed)
    epochs, trees = (2, 8) if args.smoke else (80, 300)
    test_age = features(rows, frames)
    test_zero = features(rows, frames, zero=True)
    arm_data = {
        "age": (test_age, test_age, y),
        "zero": (features(zero_rows, frames, zero=True), test_zero, zero_y),
        "shuffle": (features(rows, frames, age_override=shuffled), test_age, y),
    }
    for ai, arm in enumerate(ARMS):
        train_features, test_features, labels = arm_data[arm]
        for fi, fold in enumerate(folds):
            test = np.isin(fidx, fold)
            if done[ai, fi]:
                if any(not np.isfinite(predictions[f"{arm}_{model}"][test]).all() for model in MODELS):
                    raise ValueError(f"nonfinite completed checkpoint {arm}, fold={fi + 1}")
                continue
            net = fit_setnet(train_features[0], labels, fidx, ~test, args.seed + fi, epochs)
            with torch.inference_mode():
                predictions[f"{arm}_sn"][test] = net(*(x[test] for x in test_features[0])).numpy()
            model = GradientBoostingRegressor(max_depth=4, n_estimators=trees, learning_rate=0.05,
                                              subsample=0.8, random_state=args.seed + fi)
            model.fit(train_features[1][~test], labels[~test])
            predictions[f"{arm}_gb"][test] = model.predict(test_features[1][test])
            if any(not np.isfinite(predictions[f"{arm}_{m}"][test]).all() for m in MODELS):
                raise ValueError(f"nonfinite predictions: {arm}, fold={fi + 1}")
            done[ai, fi] = True
            atomic_write(path, lambda stream: np.savez(stream, signature=signature, done=done, **predictions))
            LOG.info("saved arm=%s fold=%d test=%d..%d rows=%d", arm, fi + 1, fold[0], fold[-1], test.sum())
    return predictions, [fold.tolist() for fold in folds]


class Metrics:
    def __init__(self, rows):
        self.rows = rows
        self.y = np.asarray([r["soft_f1"] for r in rows], np.float64)
        self.frame = np.asarray([r["frame"] for r in rows])
        self.layer = np.asarray([r["layer"] for r in rows])
        observed = {r["layer"] for r in rows}
        self.layers = [layer for layer in BUDGETS if layer in observed]
        self.age = np.asarray([max(r["ages"], default=0) for r in rows], np.int8)
        self.stale_ratio = np.asarray([r["stale_ratio"] for r in rows], np.float64)
        self.baseline = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}

    def groups(self, pred, mask, layer=None):
        output = {}
        layers = self.layers if layer is None else (layer,)
        for frame in np.unique(self.frame[mask]):
            in_frame = mask & (self.frame == frame)
            for tier in layers:
                mm = in_frame & (self.layer == tier)
                key = (int(frame), tier)
                if key not in self.baseline or mm.sum() < 2:
                    continue
                ids = np.flatnonzero(mm)
                chosen = ids[np.argmax(pred[ids])]
                oracle = ids[np.argmax(self.y[ids])]
                output[key] = (float(self.y[chosen]) - self.baseline[key],
                               float(self.y[oracle]) - float(self.y[chosen]), int(chosen == oracle))
        return output

    def summary(self, pred, mask, layer=None, within_layer=False):
        if layer is not None:
            mask = mask & (self.layer == layer)
        groups = self.groups(pred, mask, layer)
        concordance = []
        for frame in np.unique(self.frame[mask]):
            in_frame = mask & (self.frame == frame)
            cells = [in_frame & (self.layer == tier) for tier in self.layers] if within_layer else [in_frame]
            concordance.extend(v2.conc(pred[cell], self.y[cell]) for cell in cells if cell.sum() >= 2)
        concordance = [c for c in concordance if c is not None]
        gain, regret, hit = np.mean(list(groups.values()), axis=0).tolist() if groups else (None, None, None)
        capture = gain / (gain + regret) if groups and gain + regret > 0 else None
        return dict(rows=int(mask.sum()), frame_layers=len(groups), gain=gain, regret=regret, capture=capture,
                    hit_rate=hit, concordance=float(np.median(concordance)) if concordance else None)

    def report(self, pred):
        all_rows = np.ones(len(self.rows), bool)
        strata = np.searchsorted((0.0, 0.25, 0.5, 0.75), self.stale_ratio, side="left")
        by_stale = {}
        for i, label in enumerate(STALE_BINS):
            mask = strata == i
            by_stale[label] = {**self.summary(pred, mask, within_layer=True),
                              "per_layer": {layer: self.summary(pred, mask, layer) for layer in self.layers}}
        return {**self.summary(pred, all_rows),
                "per_layer": {layer: self.summary(pred, all_rows, layer) for layer in self.layers},
                "by_stale_ratio": by_stale}


def bootstrap_frame(values, statistic, seed, reps):
    if not len(values):
        return dict(delta=None, ci95=None, frames=0, defined_resamples=0)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(reps, len(values)))
    deltas = statistic(values[samples].sum(axis=1))
    estimate = float(statistic(values.sum(axis=0)))
    finite = deltas[np.isfinite(deltas)]
    if len(finite) != reps:
        LOG.warning("bootstrap: %d/%d resamples undefined due to zero oracle opportunity", reps - len(finite), reps)
    ci = np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None
    return dict(delta=estimate if math.isfinite(estimate) else None, ci95=ci,
                frames=len(values), defined_resamples=len(finite))


def paired_gains(metrics, new, old):
    mask = np.ones(len(metrics.rows), bool)
    left, right = metrics.groups(new, mask), metrics.groups(old, mask)
    cells = {}
    for key, (gain, regret, _) in left.items():
        old_gain, old_regret, _ = right[key]
        cells[key] = (gain, gain + regret, old_gain, old_gain + old_regret)
    return cells


def capture_difference(cells, args):
    totals = {}
    for (frame, _), values in cells.items():
        total = totals.setdefault(frame, np.zeros(4))
        total += values

    def statistic(sums):
        a, b, c, d = np.moveaxis(sums, -1, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((b > 0) & (d > 0), a / b - c / d, np.nan)

    return bootstrap_frame(np.asarray(list(totals.values())), statistic, args.seed, args.bootstrap)


def quality_difference(values, args):
    grouped = {}
    for frame, delta in values:
        grouped.setdefault(frame, []).append(delta)
    totals = np.asarray([[sum(deltas), len(deltas)] for deltas in grouped.values()])
    return bootstrap_frame(totals, lambda v: v[..., 0] / v[..., 1], args.seed, args.bootstrap)


def pressure_result(rows, args):
    cells = {row_key(r): r for r in rows if r["kind"].startswith("pressure_")}
    frames = sorted({frame for frame, _, _ in cells})
    observed = {layer for _, layer, _ in cells}
    by_layer, pooled = {}, {pressure_kind(dose): [] for dose in DOSES}
    feasible_pooled = {kind: [] for kind in pooled}
    for layer in PRESSURE:
        if layer not in observed:
            continue
        doses = {}
        previous = {frame: set() for frame in frames}
        for dose in DOSES:
            kind = pressure_kind(dose)
            values, feasible, ratios, stale_fractions = [], [], [], []
            for frame in frames:
                fresh = cells[(frame, layer, pressure_kind(0))]
                row = cells[(frame, layer, kind)]
                stale = {tuple(slot[:4]) for slot, age in zip(row["slots"], row["ages"], strict=True) if age}
                if (any(age not in (0, AGE_CAP) for age in row["ages"])
                        or len(stale) > pressure_count(row["k"], dose)
                        or not previous[frame] <= stale):
                    raise ValueError(f"pressure ages differ from dose specification: {row_key(row)}")
                previous[frame] = stale
                pair = (frame, row["soft_f1"] - fresh["soft_f1"])
                values.append(pair)
                ratios.append(row["stale_ratio"])
                stale_fractions.append(row["stale_block_fraction"])
                if row["valid"] and fresh["valid"]:
                    feasible.append(pair)
            pooled[kind].extend(values)
            feasible_pooled[kind].extend(feasible)
            doses[kind] = {**quality_difference(values, args), "pairs": len(values),
                           "over_budget_pairs": len(values) - len(feasible),
                           "within_budget": quality_difference(feasible, args),
                           "mean_stale_ratio": float(np.mean(ratios)),
                           "mean_stale_block_fraction": float(np.mean(stale_fractions))}
        by_layer[layer] = doses
    by_dose = {kind: {**quality_difference(values, args), "pairs": len(values),
                      "over_budget_pairs": len(values) - len(feasible_pooled[kind]),
                      "within_budget": quality_difference(feasible_pooled[kind], args)}
               for kind, values in pooled.items()}
    return {**by_dose[pressure_kind(100)], "by_dose": by_dose, "per_layer": by_layer}


def fresh_result(metrics, pred, meta, frames, args):
    rows = [r for r in meta["fresh_only"] if r["frame"] in frames]
    fresh = {(r["frame"], r["layer"]): r for r in rows}
    expected = {(f, layer) for f in frames for layer in metrics.layers}
    if set(fresh) != expected or len(fresh) != len(rows):
        raise ValueError("fresh-only data must contain one row per frame and budget")
    for row in rows:
        validate_row(row)
        if not row["valid"] or row["kind"] != "fresh_only" or any(row["ages"]):
            raise ValueError(f"invalid fresh-only arm: {row_key(row)}")
    comparisons, greedy_pairs = [], []
    for (frame, layer), control in fresh.items():
        ids = np.flatnonzero((metrics.frame == frame) & (metrics.layer == layer))
        if len(ids) == 0:
            LOG.warning("fresh-only comparison unavailable: no feasible mixed row frame=%d layer=%s", frame, layer)
            continue
        selected = metrics.rows[ids[np.argmax(pred[ids])]]
        if (frame, layer) in metrics.baseline:
            greedy_pairs.append((frame, metrics.baseline[frame, layer] - control["soft_f1"]))
        comparisons.append(dict(frame=frame, layer=layer, mixed_kind=selected["kind"],
                                delta=selected["soft_f1"] - control["soft_f1"],
                                mixed_has_old=any(selected["ages"]),
                                mixed_bytes=selected["bytes"], fresh_bytes=control["bytes"]))
    return {**quality_difference([(r["frame"], r["delta"]) for r in comparisons], args),
            "per_layer": {layer: quality_difference([(r["frame"], r["delta"]) for r in comparisons
                                                       if r["layer"] == layer], args) for layer in metrics.layers},
            "selected_rows_with_old_tiles": quality_difference([(r["frame"], r["delta"]) for r in comparisons
                                                                 if r["mixed_has_old"]], args),
            "v1_mixed_greedy_minus_fresh_only": quality_difference(greedy_pairs, args),
            "pair_rows": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="complete s9_age_gen JSON")
    parser.add_argument("--v1", type=Path, default=V1)
    parser.add_argument("--output", type=Path, help="summary JSON; NPZ and log use the same stem")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=DEFAULT_START)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="three frames from --start, short training, diagnostic only")
    args = parser.parse_args()
    if args.bootstrap < 1 or args.threads < 1 or not 0 <= args.seed < 2**32 - 5:
        parser.error("positive bootstrap/threads and a nonnegative 32-bit seed are required")
    if args.start < 0 or args.frames < (SMOKE_FRAMES if args.smoke else 5):
        parser.error("--start must be nonnegative and --frames must cover every fold")
    output = args.output or args.input.with_name(args.input.stem + ("_eval_smoke.json" if args.smoke else "_eval.json"))
    if output.suffix != ".json" or output.resolve() in (args.input.resolve(), args.v1.resolve()):
        parser.error("output must be a separate .json file")
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_log(output.with_suffix(".log"), LOG)
    torch.set_num_threads(args.threads)
    try:
        evaluate(args, output)
    except BaseException:
        LOG.exception("evaluation interrupted")
        raise
    return 0


def evaluate(args, output):
    data, v1_raw = read_json(args.input), args.v1.read_bytes()
    v1_sha = hashlib.sha256(v1_raw).hexdigest()
    if data["meta"].get("signature", {}).get("v1_sha256", v1_sha) != v1_sha:
        raise ValueError("v1 input does not match the generation signature")
    frames, rows, zero, all_rows, audit = prepare(data, json.loads(v1_raw), args)
    signature = hashlib.sha256(json.dumps({"data": data, "v1": v1_sha, "smoke": args.smoke,
                                           "threads": args.threads, "seed": args.seed}, sort_keys=True).encode()).hexdigest()
    pred, folds = out_of_fold(rows, zero, frames, args, output.with_suffix(".folds.npz"), signature)
    metrics = Metrics(rows)
    reports = {key: metrics.report(p) for key, p in pred.items()}
    cells = {m: paired_gains(metrics, pred[f"age_{m}"], pred[f"zero_{m}"]) for m in MODELS}
    comparison = {m: capture_difference(cells[m], args) for m in MODELS}
    gain_difference = {m: quality_difference([(f, gain - old_gain)
                                              for (f, _), (gain, _, old_gain, _) in cells[m].items()], args)
                       for m in MODELS}
    ablation = {m: capture_difference(paired_gains(metrics, pred[f"age_{m}"], pred[f"shuffle_{m}"]), args)
                for m in MODELS}
    pressure = pressure_result(all_rows, args)
    # fresh-only 臂需要生成阶段单独产出（meta["fresh_only"]）；本批未生成时明确跳过并在结果里留痕，
    # 不允许静默当成"没有差异"处理。
    try:
        fresh = {m: fresh_result(metrics, pred[f"age_{m}"], data["meta"], frames, args) for m in MODELS}
        fresh_skip = None
    except (ValueError, KeyError) as exc:
        fresh = None
        fresh_skip = f"fresh-only arm not generated in this batch: {exc}"
        LOG.warning(fresh_skip)
    capture_pass = {m: None if result["ci95"] is None else result["ci95"][0] > -0.02
                    for m, result in comparison.items()}
    pressure_ci = pressure["ci95"]
    drop = ablation["sn"]["delta"]
    pair_path = output.with_name(output.stem + "_pred.npz")
    delta_y = save_predictions(pair_path, metrics, zero, pred, cells, comparison, gain_difference)
    summary = dict(rows=len(rows), dropped_invalid=sum(not r["valid"] for r in rows), frames=frames, folds=folds,
                   layers=metrics.layers,
                   **row_counts(all_rows, len(rows)), **audit,
                   smoke=args.smoke, age_stratum="stale byte ratio; paired within (frame, layer)",
                   bootstrap=args.bootstrap,
                   requested_40_frame_5fold=bool(len(folds) == 5 and all(len(f) == 40 for f in folds)),
                   setnet=reports["age_sn"], gbdt=reports["age_gb"], arms=reports,
                   paired_age_minus_zero_capture=comparison, age_minus_shuffled_capture=ablation,
                   paired_age_minus_zero_gain=gain_difference,
                   paired_mixed_minus_zero_soft_f1=quality_difference(list(zip(metrics.frame, delta_y)), args),
                   pressure_d100_minus_d00=pressure, selected_mixed_minus_fresh_only=fresh,
                   fresh_only_skipped=fresh_skip,
                   criteria=None if args.smoke else {
                       "capture_ci_lower_gt_minus_2pp": capture_pass,
                       "pressure_delta_negative_ci_excludes_zero": None if pressure_ci is None else (
                           pressure["delta"] < 0 and pressure_ci[1] < 0),
                       "shuffle_drop_ge_1pp": None if drop is None else drop >= 0.01,
                       "fresh_only_compared": (False if fresh is None
                                               else all(result["frames"] > 0 for result in fresh.values())),
                   }, predictions=str(pair_path))
    write_json(output, summary)
    for model in MODELS:
        LOG.info("capture_ci_lower_gt_minus_2pp %s=%s ci95=%s%s", model, capture_pass[model],
                 comparison[model]["ci95"], " (smoke diagnostic)" if args.smoke else "")
    LOG.info("capture setnet=%s gbdt=%s saved %s and %s", summary["setnet"]["capture"],
             summary["gbdt"]["capture"], output, pair_path)


def save_predictions(path, metrics, zero, pred, cells, capture, gain):
    rows = metrics.rows
    zero_y = np.asarray([r["soft_f1"] for r in zero], np.float64)
    delta_y = metrics.y - zero_y
    arrays = dict(pred_sn=pred["age_sn"], pred_gb=pred["age_gb"], y=metrics.y, frame=metrics.frame,
                  layer=metrics.layer, age=metrics.age, stale_ratio=metrics.stale_ratio,
                  kind=np.asarray([r["kind"] for r in rows]),
                  y_zero=zero_y, delta_y=delta_y,
                  pred_zero_sn=pred["zero_sn"], pred_zero_gb=pred["zero_gb"],
                  delta_pred_sn=pred["age_sn"] - pred["zero_sn"], delta_pred_gb=pred["age_gb"] - pred["zero_gb"],
                  pred_shuffle_sn=pred["shuffle_sn"], pred_shuffle_gb=pred["shuffle_gb"],
                  age_hist=np.asarray([np.bincount(r["ages"], minlength=4) for r in rows]))
    keys = list(cells["sn"])
    arrays["paired_frame"] = np.asarray([f for f, _ in keys], dtype=metrics.frame.dtype)
    arrays["paired_layer"] = np.asarray([layer for _, layer in keys], dtype=metrics.layer.dtype)
    for model in MODELS:
        components = np.asarray([cells[model][key] for key in keys]).reshape(-1, 4)
        arrays[f"paired_delta_gain_{model}"] = components[:, 0] - components[:, 2]
        for name, result in (("capture", capture[model]), ("gain", gain[model])):
            arrays[f"{name}_delta_{model}"] = np.asarray(result["delta"], dtype=float)
            ci = result["ci95"] if result["ci95"] is not None else [np.nan, np.nan]
            arrays[f"{name}_ci95_{model}"] = np.asarray(ci, dtype=float)
    atomic_write(path, lambda stream: np.savez(stream, **arrays))
    return delta_y


if __name__ == "__main__":
    sys.exit(main())

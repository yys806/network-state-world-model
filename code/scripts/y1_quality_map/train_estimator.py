"""PIJWM S7.5 quality estimation on CPU. Supply one or more --labels files."""

import argparse
from pathlib import Path
import json

import numpy as np


TYPES = ("E", "V", "R", "D")
BLOCK = (*TYPES, "source_id", "x", "y", "bytes", "energy", "age")
CONTEXT = ("k", "bytes", "k_max", "n_visible_src", "ego_speed", "turn_intensity", "budget")
TARGETS = {"gt", "tp", "fp", "soft_f1"}
METADATA = {"frame", "ids", "slots", "ages", "layer", "sampler", "kind"}


def check_schema():
    # Closed lists also exclude unknown derived fields. Labels stay outside X.
    names = set(BLOCK + CONTEXT)
    if names & TARGETS or BLOCK != ("E", "V", "R", "D", "source_id", "x", "y",
                                    "bytes", "energy", "age") or CONTEXT != (
            "k", "bytes", "k_max", "n_visible_src", "ego_speed", "turn_intensity", "budget"):
        raise AssertionError("unexpected or truth-derived feature")


def block_features(row):
    check_schema()
    extra = set(row) - METADATA - TARGETS - set(CONTEXT)
    if extra:
        raise AssertionError(f"unregistered columns: {sorted(extra)}")
    blocks = []
    for key, slot, age in zip(row["ids"], row["slots"], row["ages"], strict=True):
        src, source_id, x, y, energy, size = slot
        if tuple(key) != (src, source_id, x, y) or src not in TYPES:
            raise ValueError("block ID disagrees with slot")
        if type(size) is not int or size <= 0 or energy < 0 or age < 0:
            raise ValueError("invalid block measurements")
        blocks.append([*(int(src == t) for t in TYPES), source_id, x, y, size, energy, age])
    if not 0 < len(blocks) == row["k"] <= row["k_max"]:
        raise ValueError("invalid subset size")
    if len(set(map(tuple, row["ids"]))) != len(blocks):
        raise ValueError("duplicate block")
    if not sum(s[5] for s in row["slots"]) == row["bytes"] <= row["budget"]:
        raise ValueError("byte mismatch")
    result = np.asarray(blocks, dtype=np.float32)
    if result.shape != (row["k"], len(BLOCK)) or not np.isfinite(result).all():
        raise ValueError("invalid block features")
    return result


def features(row):
    blocks = block_features(row)
    ctx = np.asarray([row[name] for name in CONTEXT], dtype=np.float32)
    if ctx.shape != (len(CONTEXT),) or not np.isfinite(ctx).all():
        raise ValueError("invalid context")
    counts = blocks[:, :len(TYPES)].sum(axis=0)
    sources = len({tuple(key[:2]) for key in row["ids"]})
    quantiles = np.quantile(blocks[:, BLOCK.index("energy")], [0, .25, .5, .75, .95, 1])
    return blocks, ctx, np.r_[ctx, counts, sources, quantiles]


def load_labels(paths):
    rows, seen = [], set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["meta"]
        first, last = meta["frames"]
        if not meta["finished_at"] or len(data["rows"]) != meta["n_forwards"]:
            raise ValueError(f"{path}: incomplete label file")
        counts = dict.fromkeys(range(first, last + 1), 0)
        for row in data["rows"]:
            frame = row["frame"]
            key = frame, tuple(sorted(map(tuple, row["ids"])))
            if key in seen or frame not in counts or row["budget"] != meta["budget"]:
                raise ValueError(f"{path}: duplicate or inconsistent row at frame {frame}")
            counts[frame] += 1
            seen.add(key)
            rows.append(row)
        if not counts or any(n != meta["n_subset"] for n in counts.values()):
            raise ValueError(f"{path}: incomplete frame coverage")
    return rows


def network():
    import torch
    from torch import nn

    class Estimator(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(nn.Linear(len(BLOCK), 64), nn.ReLU(),
                                       nn.Linear(64, 64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(128 + len(CONTEXT), 64), nn.ReLU(),
                                      nn.Linear(64, 1))

        def forward(self, blocks, mask, context):
            z = self.block(blocks) * mask
            total = z.sum(1)
            mean = total / mask.sum(1)
            return self.head(torch.cat((total, mean, context), dim=1)).squeeze(1)

    return Estimator()


def fit_predict(train, test, seed):
    """Fit all transformations and both regressors using this training fold only."""
    import torch
    from sklearn.ensemble import GradientBoostingRegressor

    torch.manual_seed(seed)
    model = network()
    params = sum(p.numel() for p in model.parameters())
    if not 10000 <= params <= 30000:
        raise AssertionError(f"parameter count {params} outside registration")
    xb, xc, xt = zip(*(features(row) for row in train))

    def normalization(x):
        # A constant training column (e.g. source count) has no fitted scale.
        std = x.std(0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1
        return x.mean(0, dtype=np.float64).astype(np.float32), std

    b_mean, b_std = normalization(np.concatenate(xb))
    c_mean, c_std = normalization(np.stack(xc))

    def tensors(blocks, ctx):
        x = [torch.from_numpy((b - b_mean) / b_std) for b in blocks]
        lengths = torch.tensor([len(b) for b in x])
        padded = torch.nn.utils.rnn.pad_sequence(x, batch_first=True)
        mask = torch.arange(padded.shape[1])[None, :] < lengths[:, None]
        return padded, mask.unsqueeze(-1), torch.from_numpy((np.stack(ctx) - c_mean) / c_std)

    inputs = tensors(xb, xc)
    y = np.asarray([r["soft_f1"] for r in train], float)
    center, scale = float(y.mean()), max(float(y.std()), 1e-6)
    target = torch.tensor((y - center) / scale, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(60):
        for idx in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            pred = model(*(x[idx] for x in inputs))
            loss = torch.nn.functional.smooth_l1_loss(pred, target[idx], beta=0.5)
            loss.backward()
            optimizer.step()
    tree = GradientBoostingRegressor(n_estimators=200, learning_rate=.05, max_depth=3,
                                     random_state=seed).fit(np.stack(xt), y)
    tb, tc, tt = zip(*(features(row) for row in test))
    model.eval()
    with torch.no_grad():
        def predict(data):
            return (model(*data).numpy().astype(float) * scale + center).clip(0, 1)

        train_mae = float(np.mean(np.abs(predict(inputs) - y)))
        prediction = predict(tensors(tb, tc))
    return prediction, tree.predict(np.stack(tt)), params, train_mae


def metrics(rows, prediction):
    from scipy.stats import spearmanr

    def rho(x, y):
        if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return None
        return float(spearmanr(x, y).statistic)

    truth = np.array([r["soft_f1"] for r in rows], float)
    frames = np.array([r["frame"] for r in rows])
    sizes = np.array([r["k"] for r in rows])
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid predictions")
    err = np.abs(prediction - truth)
    within = {}
    for frame in np.unique(frames):
        mask = frames == frame
        within[int(frame)] = rho(prediction[mask], truth[mask])
    undefined = [f for f, value in within.items() if value is None]
    # Do not silently drop constant frames to get a passing median.
    median = None if undefined else float(np.median(list(within.values())))
    mae = float(err.mean())
    cross = rho(prediction, truth) if len(within) > 1 else None
    by_k = {str(k): float(err[sizes == k].mean()) for k in np.unique(sizes)}
    return {"G_A_frame_spearman_median": median, "G_B_mae": mae,
            "G_C_cross_frame_spearman": cross, "G_D_mae_by_k": by_k,
            "undefined_spearman_frames": undefined,
            "pass": {"G_A": median is not None and median >= .70, "G_B": mae <= .05,
                     "G_C": cross is not None and cross >= .60,
                     "G_D": all(v <= .08 for v in by_k.values())}}


def evaluate(rows, holdout, seed):
    import torch
    from sklearn.model_selection import GroupKFold

    torch.set_num_threads(1)
    train = [r for r in rows if r["frame"] not in holdout]
    test = [r for r in rows if r["frame"] in holdout]
    missing = set(holdout) - {r["frame"] for r in test}
    if missing:
        raise ValueError(f"missing holdout frames: {sorted(missing)}")
    groups = np.array([r["frame"] for r in train])
    if len(np.unique(groups)) < 5:
        raise ValueError("need at least five training frames outside holdout")
    if not all(0 <= r["soft_f1"] <= 1 for r in rows):
        raise ValueError("invalid soft F1")
    folds = []
    for fit, val in GroupKFold(n_splits=5).split(train, groups=groups):
        if set(groups[fit]) & set(groups[val]):
            raise AssertionError("frame leakage")
        valid = [train[i] for i in val]
        pred, tree, _, fit_mae = fit_predict([train[i] for i in fit], valid, seed)
        y = np.array([r["soft_f1"] for r in valid])
        folds.append(dict(validation_frames=np.unique(groups[val]).tolist(),
                          train_mae=fit_mae, validation_mae=float(np.abs(pred - y).mean()),
                          gbdt_mae=float(np.abs(tree - y).mean())))
    pred, tree, params, _ = fit_predict(train, test, seed)
    mean = np.mean([r["soft_f1"] for r in train])
    baseline = float(np.mean([abs(r["soft_f1"] - mean) for r in test]))
    return dict(n_train=len(train), n_test=len(test), params=params, folds=folds,
                baseline_mean_mae=baseline, gbdt=metrics(test, tree), **metrics(test, pred))


def main():
    from gen_subset_labels import frame_range
    from s9_age_gen import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", type=Path, required=True)
    parser.add_argument("--holdout", type=frame_range, default="200-239")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(load_labels(args.labels), args.holdout, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

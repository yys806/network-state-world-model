"""Recheck selected historical results and checkpoints from local PI-JWM files."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics

import numpy as np
import torch
from scipy.stats import spearmanr

from airv2x_pipeline.verify_holdout import ARCHIVE, verify
from y1_quality_map.checkpoint_io import load_weights
from y1_quality_map.y132_cross_scene11 import SetNet, load_a, load_b, pad
from y1_quality_map.y132_robust import RobustFit
from y1_quality_map.y2_age_discount import evaluate as evaluate_age_discount


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "code/artifacts"
Y1 = ARCHIVE.parent / "s9v4"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replay_y1(run):
    data = json.loads(run.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for i, frame in enumerate(data["row_frame"]):
        groups[frame].append(i)
    labels = data["row_y"]
    if len(groups) != data["n_frames"] or len(labels) != data["n_rows"]:
        raise ValueError(f"Incomplete saved Y1 rows: {run}")
    metrics = {}
    for method, predictions in data["pred"].items():
        if len(predictions) != len(labels) or len(labels) != len(data["row_frame"]):
            raise ValueError(f"{method}: incomplete predictions or labels in {run}")
        regret = []
        for indices in groups.values():
            if len(indices) < 2 or any(predictions[i] is None for i in indices):
                continue
            selected = max(indices, key=predictions.__getitem__)
            regret.append(max(labels[i] for i in indices) - labels[selected])
        expected = data["results"][method]
        actual = round(statistics.mean(regret), 4)
        if actual != expected["regret_mean"] or len(regret) != expected["n_frames"]:
            raise ValueError(f"{method}: historical mean regret differs from {run}")
        metrics[method] = {"mean_regret": actual, "frames": len(regret)}
    return {"file": run.name, "seed": data["seed"], "metrics": metrics}


def check_y1_weights():
    checks = {}
    for path in sorted(Y1.glob("u_final*.pt")):
        saved = load_weights(path)
        dim = saved["state"]["phi.0.weight"].shape[1]
        if dim not in (7, 11, 15) or tuple(saved["mu"].shape) != (dim,) or tuple(saved["sd"].shape) != (dim,):
            raise ValueError(f"Incompatible SetNet features: {path}")
        net = SetNet(dim).eval()
        net.load_state_dict(saved["state"], strict=True)
        mask = torch.ones(1, 2)
        output = net(torch.zeros(1, 2, dim), mask, torch.zeros(1, 2))
        if output.shape != (1,) or not torch.isfinite(output).all():
            raise ValueError(f"SetNet CPU forward failed: {path}")
        claimed = saved.get("dim", dim)
        checks[path.name] = {"sha256": checksum(path), "actual_input_dim": dim, "declared_input_dim": claimed,
                             "forward_finite": True, "matches_declared_dim": claimed == dim}
    if not checks:
        raise FileNotFoundError(f"No archived SetNet checkpoints at {Y1}")
    return checks


def replay_robust_cross_scene():
    checkpoint = load_weights(Y1 / "u_final11_robust.pt")
    n_max = checkpoint["n_max"]
    source_features = json.loads((Y1 / "y132_block_features.json").read_text(encoding="utf-8"))
    source_blocks, source_mask, _, _ = pad(load_a(Y1.parent), source_features, n_max)
    # The original file did not serialize RobustFit. Reconstruct it using scene A only.
    fitted = RobustFit().fit(source_blocks, source_mask)
    rows = load_b(Y1 / "s8_labels.json")
    features = json.loads((Y1 / "y132_block_features_s8.json").read_text(encoding="utf-8"))
    blocks, mask, extra, labels = pad(rows, features, n_max)
    blocks = (fitted.transform(blocks, mask) - checkpoint["mu"]) / checkpoint["sd"]
    extra = (extra - checkpoint["emu"]) / checkpoint["esd"]
    model = SetNet().eval()
    model.load_state_dict(checkpoint["state"], strict=True)
    predictions = model(*(torch.from_numpy(values) for values in (blocks, mask, extra))).numpy()
    frames = np.array([row["frame"] for row in rows])
    within = []
    for frame in np.unique(frames):
        selected = frames == frame
        if np.ptp(predictions[selected]) and np.ptp(labels[selected]):
            within.append(spearmanr(predictions[selected], labels[selected]).statistic)
    results = {"n_rows_b": len(rows), "n_frames_b": len(np.unique(frames)),
               "X_B_mae": round(float(np.abs(predictions - labels.astype(float)).mean()), 4),
               "X_A_frame_spearman_median": round(float(np.median(within)), 4),
               "X_C_cross_frame_spearman": round(float(spearmanr(predictions, labels).statistic), 4)}
    reported = json.loads((Y1 / "cross_scene11_robust.json").read_text(encoding="utf-8"))
    expected = {key: reported[key] for key in results}
    return {"recomputed": results, "reported": expected, "matches_report": results == expected}


def replay_age_discount():
    data = Y1.parent / "s9v3/s9_age_merged.json"
    checkpoint = Y1 / "u_final.pt"
    result = evaluate_age_discount(data, checkpoint, historical_features=True)
    reported = json.loads((Y1 / "age_discount.json").read_text(encoding="utf-8"))
    different_fields = [key for key, value in reported.items() if result[key] != value]
    if different_fields:
        raise ValueError(f"Historical age-discount output differs in: {', '.join(different_fields)}")
    return {"rows": result["n_rows"], "matching_fields": len(reported),
            "historical_feature_errors_reproduced": True, "recomputed": result}


def checkpoint_inventory():
    seen = {}
    files = []
    for current, dirs, names in os.walk(ARTIFACTS):
        dirs[:] = sorted(d for d in dirs if not Path(current, d).is_symlink()
                         and not any(term in d.lower() for term in ("locked", "backup", "airv2x_test")))
        for name in sorted(names):
            path = Path(current, name)
            if path.suffix.lower() not in {".pt", ".pth", ".ckpt"} or path.is_symlink():
                continue
            sha256 = checksum(path)
            if sha256 not in seen:
                try:
                    load_weights(path)
                    seen[sha256] = {"status": "cpu_readable"}
                except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
                    seen[sha256] = {"status": "not_read", "error_type": type(error).__name__, "detail": str(error)}
            files.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256, **seen[sha256]})
    return {"files": dict(Counter(row["status"] for row in files)),
            "unique_contents": dict(Counter(row["status"] for row in seen.values())), "inventory": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-weights", action="store_true", help="include a read-only inventory of local artifact tensors")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        ap = verify(ARCHIVE / "s3v233.pkl", ARCHIVE / "s3v233.json")
        result = {
            "airv2x_ap": ap,
            "y1_saved_predictions": [replay_y1(Y1 / name) for name in ("kill_experiment.json", "kill_experiment_seed1.json")],
            "y1_weights": check_y1_weights(),
            "y1_robust_cross_scene": replay_robust_cross_scene(),
            "y2_age_discount": replay_age_discount(),
        }
    if args.all_weights:
        result["checkpoint_files"] = checkpoint_inventory()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ap["passed"] and result["y1_robust_cross_scene"]["matches_report"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

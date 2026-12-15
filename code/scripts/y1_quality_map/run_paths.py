"""Locate copied Y1 inputs and allocate a separate directory for new runs."""

import os
from pathlib import Path
from tempfile import mkdtemp


EXPERIMENTS = Path(__file__).resolve().parents[2] / "artifacts/experiments"
IMPORTED_RESULTS = EXPERIMENTS / "hermes-yan-20261215/results"
RESULTS = Path(os.environ.get("PIJWM_Y1_RESULTS", str(IMPORTED_RESULTS))).resolve()


def run_directory(name: str) -> Path:
    directory = EXPERIMENTS / "y1_quality_mapping"
    directory.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{name}-", dir=directory))


def checked_output(path: str | Path) -> Path:
    target = Path(path).resolve()
    if target.is_relative_to(IMPORTED_RESULTS.resolve()) or target.is_relative_to(RESULTS):
        raise ValueError(f"Output would overwrite archived or input data: {target}")
    return target

# -*- coding: utf-8 -*-
"""0.3.6 B3 前置探查：融合入口的特征张量结构与「源顺序」在哪。

B3 必须能回答「哪个块属于哪个源」，否则无法做偏置检查。
本脚本只探查结构，不落账单。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import types

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
INFO = {}

_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    X.append({
        "x_shape": tuple(x.shape),
        "x_dtype": str(x.dtype),
        "record_len": record_len.detach().cpu().tolist() if hasattr(record_len, "detach") else record_len,
        "psm_shape": tuple(psm_single.shape),
        "pairwise_shape": tuple(pairwise_t_matrix.shape) if hasattr(pairwise_t_matrix, "shape") else None,
    })
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched
X = []

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

print("=== batch 顶层键（第一帧）===")
for i, batch in enumerate(dl):
    if i >= 1:
        break
    top = list(batch.keys()) if isinstance(batch, (dict,)) else "非 dict"
    print(f"  类型 {type(batch).__name__}，键 {top}")

    # 常见位置：batch['ego'] 或 batch[agent_id]
    def dump(d, depth=0, prefix=""):
        if depth > 2 or not isinstance(d, dict):
            return
        for k, v in d.items():
            t = type(v).__name__
            extra = ""
            if hasattr(v, "shape"):
                extra = f" shape={tuple(v.shape)}"
            elif isinstance(v, (list, tuple)):
                extra = f" len={len(v)}"
            elif isinstance(v, str):
                extra = f" = {v}"
            print("  " * (depth + 1) + f"{prefix}{k}: {t}{extra}")
            if isinstance(v, dict):
                dump(v, depth + 1)

    dump(batch)

    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)

print("\n=== 融合入口捕获 ===")
for i, c in enumerate(X[:3]):
    print(f"  第 {i} 次: {c}")

INFO["captures"] = X[:5]
import json
with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/b3_probe.json", "w", encoding="utf-8") as f:
    json.dump(INFO, f, ensure_ascii=False, indent=2)
print("\n已写 b3_probe.json")

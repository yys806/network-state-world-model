# -*- coding: utf-8 -*-
"""探针：ego batch 里到底有哪些键、origin_lidar 存不存在、形状是什么。"""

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

sys.path.insert(0, str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069"))
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD)

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

md = sys.argv[1]
with open(os.path.join(md, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
batch = next(iter(dl))
ego = batch["ego"]
print("=== ego 顶层键 ===")
for k, v in ego.items():
    if isinstance(v, torch.Tensor):
        print(f"  {k}: Tensor {tuple(v.shape)} {v.dtype}")
    elif isinstance(v, np.ndarray):
        print(f"  {k}: ndarray {v.shape} {v.dtype}")
    elif isinstance(v, list):
        print(f"  {k}: list len={len(v)} 首元素类型={type(v[0]).__name__}")
        if v and isinstance(v[0], torch.Tensor):
            print(f"      首元素 shape {tuple(v[0].shape)}")
    elif isinstance(v, dict):
        print(f"  {k}: dict keys={list(v.keys())[:6]}")
    else:
        print(f"  {k}: {type(v).__name__}")

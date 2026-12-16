# -*- coding: utf-8 -*-
"""探针：__getitem__ 返回的样本里点云字段叫什么、形状如何、各源数量。"""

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
smp = ds[0]

print("=== 样本顶层键 ===", list(smp.keys()))
ego = smp.get("ego", smp)
print("\n=== ego 内与点云相关的键 ===")
for k, v in ego.items():
    if any(t in k.lower() for t in ["lidar", "point", "pts", "voxel", "cav"]):
        if isinstance(v, np.ndarray):
            print(f"  {k}: ndarray {v.shape} {v.dtype}")
        elif isinstance(v, torch.Tensor):
            print(f"  {k}: Tensor {tuple(v.shape)} {v.dtype}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)}")
            for i, e in enumerate(v[:4]):
                if isinstance(e, np.ndarray):
                    print(f"      [{i}] ndarray {e.shape}")
                elif isinstance(e, torch.Tensor):
                    print(f"      [{i}] Tensor {tuple(e.shape)}")
                else:
                    print(f"      [{i}] {type(e).__name__}")
        elif isinstance(v, dict):
            print(f"  {k}: dict keys={list(v.keys())[:8]}")
        else:
            print(f"  {k}: {type(v).__name__}")

# 看各 cav 是否有单独字段
print("\n=== 是否有 cav1..cavN 字段 ===")
cavs = [k for k in ego if k.startswith("cav")]
print("  cav 字段:", cavs[:12], f"共 {len(cavs)}")
for c in cavs[:3]:
    sub = ego[c]
    if isinstance(sub, dict):
        print(f"  {c}: keys={list(sub.keys())[:8]}")
        for kk, vv in sub.items():
            if isinstance(vv, np.ndarray):
                print(f"      {kk}: ndarray {vv.shape}")

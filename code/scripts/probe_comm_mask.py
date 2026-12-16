# -*- coding: utf-8 -*-
"""
探针：Where2comm 的通信掩码在 threshold=0.01 下实际放行多少格。
用来确认「同步全传基线」是不是真的全传。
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

sys.path.insert(0, str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069"))
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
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

thr = hypes["model"]["args"]["where2com_fusion"]["communication"]["threshold"]
print(f"threshold = {thr}")

ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(md, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
batch = next(iter(dl))

with torch.no_grad():
    out = model(batch["ego"])
# out 是 dict
print("模型输出键:", list(out.keys()) if isinstance(out, dict) else type(out))
if isinstance(out, dict):
    cm = out.get("comm_rate")
    print(f"整体通信率 comm_rate = {cm}")
    com = out.get("com")
    if com is not None:
        print(f"com 统计: shape {tuple(com.shape)}, 均值 {float(com.mean()):.4f}, "
              f"最小 {float(com.min()):.4f}, 最大 {float(com.max()):.4f}")
        # 各尺度
        if com.dim() >= 3:
            for s in range(com.shape[-3] if com.dim() == 4 else 1):
                sub = com[:, s] if com.dim() == 4 else com
                print(f"  尺度 {s}: 放行比例 {float((sub > 0.5).float().mean()):.4f}")
    print(f"\n若 comm_rate ≈ 1.0 → 同步基线确实是全传")

# -*- coding: utf-8 -*-
"""
精确测 Where2comm 通信掩码：直接截获 _get_communication_mask 的返回值，
统计每个远端源实际放行的格子比例，而不是依赖输出字典里可能错位的标量。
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
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

CAPTURED = []


def install_hook():
    """截获 Communication.forward 返回的通信掩码。"""
    target = W.Communication
    _orig = target.forward

    def patched(self, batch_confidence_maps, B):
        masks, rates = _orig(self, batch_confidence_maps, B)
        with torch.no_grad():
            m = masks.detach()
            n_agent = m.shape[0] if m.dim() > 1 else 1
            CAPTURED.append({
                "shape": tuple(m.shape),
                "rate": float(rates),
                "per_agent": [float(x) for x in m.reshape(n_agent, -1).mean(dim=1)],
                "total_ones": int(m.sum().item()),
                "total_cells": int(m.numel()),
            })
        return masks, rates

    target.forward = patched
    print("已挂钩 Communication.forward")
    return True


md = sys.argv[1]
with open(os.path.join(md, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

thr = hypes["model"]["args"]["where2com_fusion"]["communication"]["threshold"]
print(f"threshold = {thr}")

if not install_hook():
    sys.exit(1)

ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(md, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
batch = next(iter(dl))

with torch.no_grad():
    _ = model(batch["ego"])

print(f"\n截获 {len(CAPTURED)} 次通信掩码（多尺度 each 一次）")
for i, c in enumerate(CAPTURED):
    print(f"  尺度 {i}: 掩码 shape {c['shape']}, 整体放行率 {c['rate']:.6f}")
    print(f"          逐源放行率 {[round(x,4) for x in c['per_agent']]}")
    print(f"          放行格 {c['total_ones']} / {c['total_cells']}")

if CAPTURED:
    allr = [c["rate"] for c in CAPTURED]
    print(f"\n=== 判决 ===")
    print(f"各尺度放行率 {allr}")
    if all(r > 0.999 for r in allr):
        print("→ 全部放行，该配置就是「显式全传」，同步基线成立")
    else:
        print("→ 存在屏蔽，同步基线不是全传，需要单独构造全传基线")

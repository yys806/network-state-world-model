# -*- coding: utf-8 -*-
"""验证类别索引是否整体差 1：对每个 GT 找 BEV IoU 最高的预测，统计类别差分布。"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import types
from collections import Counter

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml
import opencood.hypes_yaml.yaml_utils as yaml_utils  # noqa: F401
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils, inference_utils
from opencood.utils import common_utils
from torch.utils.data import DataLoader
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (
    IntermediateFusionDatasetAirv2x as _IFD)

_orig_pp = _IFD.post_process


def _pp(self, *a, **k):
    out = _orig_pp(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

model_dir = sys.argv[1]
with open(os.path.join(model_dir, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(model_dir, model, 16)
model.eval()
dl = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=ds.collate_batch_test, shuffle=False)

deltas = Counter()
for i, batch in enumerate(dl):
    if i >= 2:
        break
    with torch.no_grad():
        pb, ps, pl, gb, gcl, gtl = inference_utils.inference_intermediate_fusion_airv2x(
            batch, model, ds)
    if pb is None or gb is None:
        print(f"帧 {i}: 空")
        continue
    P = common_utils.torch_tensor_to_numpy(pb)
    G = common_utils.torch_tensor_to_numpy(gb)
    plab = common_utils.torch_tensor_to_numpy(pl).astype(int)
    dpoly = list(common_utils.convert_format(P))
    gpoly = list(common_utils.convert_format(G))
    print(f"\n=== 帧 {i}：预测 {len(P)} / GT {len(G)} ===")
    print(f"  GT 类别 {Counter(list(gcl))}")
    print(f"  预测类别 {Counter(plab.tolist())}")
    rows = []
    for j in range(len(G)):
        ious = [float(common_utils.compute_iou(d, [gpoly[j]])[0]) for d in dpoly]
        k = int(np.argmax(ious))
        rows.append((int(gcl[j]), int(plab[k]), ious[k]))
        if ious[k] > 0.3:
            deltas[int(gcl[j]) - int(plab[k])] += 1
    print("  GT类别 / 最匹配预测类别 / BEV IoU（前 12）:")
    for r in rows[:12]:
        print(f"    GT {r[0]:>2} ← 预测 {r[1]:>2}   IoU {r[2]:.3f}")
    print(f"  类别差（GT - 预测，IoU>0.3 的配对）分布: {dict(deltas)}")

# -*- coding: utf-8 -*-
"""
探针：掩码 11 行与逐源点云的对应关系。
判据：ego 车在 ego 坐标系原点附近，其点云应大量聚集在 (0,0) 周围。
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
ego = smp.get("ego", smp)

groups = [
    ("veh", ego.get("original_lidar_vis_veh_list")),
    ("rsu", ego.get("original_lidar_vis_rsu_list")),
    ("drone", ego.get("original_lidar_vis_drone_list")),
]
print("=== 逐源点云（ego 系、已裁剪）===")
flat = []
for tag, lst in groups:
    if not isinstance(lst, list):
        print(f"  {tag}: 缺失")
        continue
    for i, p in enumerate(lst):
        A = np.asarray(p)
        if A.ndim != 2 or A.shape[0] == 0:
            print(f"  {tag}[{i}]: 空")
            flat.append(None)
            continue
        d0 = np.hypot(A[:, 0], A[:, 1])
        near = float((d0 < 3.0).mean())
        print(f"  {tag}[{i}]: {A.shape[0]:6d} 点  "
              f"x[{A[:,0].min():7.1f},{A[:,0].max():7.1f}] "
              f"y[{A[:,1].min():7.1f},{A[:,1].max():7.1f}] "
              f"z[{A[:,2].min():6.1f},{A[:,2].max():6.1f}]  "
              f"原点3m内占比 {near:.3f}")
        flat.append((tag, i, A))

print(f"\n合计 {len(flat)} 个源")
print("\n=== 判断 ego（原点 3m 内占比最高的应是 ego 车）===")
cands = [(f[3], f[0], f[1]) for f in flat if f and f[2].shape[0] > 0]
cands.sort(reverse=True)
for near, tag, i in cands[:4]:
    print(f"  {tag}[{i}]: {near:.3f}")

print("\n=== ego 位姿对照 ===")
print("  ego_lidar_pose_list:", ego.get("ego_lidar_pose_list"))
print("  record_len:", ego.get("record_len"))
print("  prior_encoding shape:", tuple(ego["prior_encoding"].shape))
pe = np.asarray(ego["prior_encoding"])
print("  prior_encoding[0] 前 4 行（含类型/速度/时延?）:")
print(pe[0][:4])

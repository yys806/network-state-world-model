# -*- coding: utf-8 -*-
"""探针：确认 config 里的目录键与实际加载的场景，排除「改了 config 却还在读旧目录」。"""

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
print("root_dir     =", hypes.get("root_dir"))
print("validate_dir =", hypes.get("validate_dir"))
print("test_dir     =", hypes.get("test_dir"))

ds = build_dataset(hypes, visualize=False, train=False)
print(f"\n样本数 {len(ds)}")
print(f"场景数 {len(ds.scenario_database)}")

# 每个场景的 key 与帧数
for si, (name, db) in enumerate(ds.scenario_database.items()):
    cavs = [k for k in db if k != "ego"]
    tkeys = [k for k in db[cavs[0]].keys() if k != "ego"] if cavs else []
    print(f"  场景 {si}: {name} | {len(cavs)} 个 cav | {len(tkeys)} 帧 | 帧号 {tkeys[:8]}")

# 取第一帧，打印其中任一物体文件路径，确认物理来源
db0 = ds.scenario_database[0]
c0 = [k for k in db0 if k != "ego"][0]
t0 = [k for k in db0[c0].keys() if k != "ego"][0]
info = db0[c0][t0]
objs = info.get("objects")
p = objs[0] if isinstance(objs, list) else objs
print(f"\n样本来源文件: {p}")

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
for i, b in enumerate(dl):
    if i >= 1:
        break
    g = np.asarray(b["ego"]["object_bbx_center"]).reshape(-1, 7)
    m = np.asarray(b["ego"]["object_bbx_mask"]).reshape(-1)
    gv = g[m == 1]
    print(f"  首帧 GT {len(gv)} 个, y 跨度 {np.ptp(gv[:,1]):.2f} m")

# -*- coding: utf-8 -*-
"""
诊断 GT 框为什么被压扁：检查 AirV2X 官方 loader 算出来的 GT 中心 vs 原始 objects.pkl。

关注：
  1. object_bbx_center 的分布（是不是被压成一条线）
  2. objects.pkl 里原始 location 的分布
  3. 两者的关系（说明投影哪一步出错）
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import pickle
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
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.utils import airv2x_utils as U  # noqa: E402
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
gt = np.asarray(ego["object_bbx_center"]).reshape(-1, 7)
mask = np.asarray(ego["object_bbx_mask"]).reshape(-1)
gv = gt[mask == 1]
print(f"\n=== 官方 loader 给出的 GT（{len(gv)} 个有效）===")
print("  前 5 个 (x, y, z, h/l/w..., yaw):")
for r in gv[:5]:
    print("   ", np.round(r, 3))
print(f"  x [{gv[:,0].min():.2f}, {gv[:,0].max():.2f}]")
print(f"  y [{gv[:,1].min():.2f}, {gv[:,1].max():.2f}]")
print(f"  z [{gv[:,2].min():.2f}, {gv[:,2].max():.2f}]")

# 取出 objects.pkl 原始值
scenario_idx = int(np.asarray(ego["scenario_index_list"]).ravel()[0]) if "scenario_index_list" in ego else 0
print(f"\n  scenario_index = {scenario_idx}")
db = ds.scenario_database[scenario_idx]
first_cav = list(db.keys())[0]
ts_keys = [k for k in db[first_cav].keys() if k != "ego"]
print(f"  该场景 cav 数 {len([k for k in db if k != 'ego'])}，时间戳键样例 {ts_keys[:3]}")
tkey = ts_keys[0]
objs_path = None
for cav in db:
    if cav == "ego":
        continue
    info = db[cav].get(tkey, {})
    if "objects" in info and info["objects"]:
        objs_path = info["objects"][0] if isinstance(info["objects"], list) else info["objects"]
        break
if objs_path is None:
    print("  找不到 objects 路径")
    sys.exit()

print(f"  objects 文件: {objs_path}")
with open(objs_path, "rb") as f:
    objs = pickle.load(f)
dyn = {k: v for k, v in objs.items() if v.get("class") in [1, 2, 3, 4, 5, 6]}
print(f"\n=== objects.pkl 原始（动态 {len(dyn)} 个）===")
locs = np.array([np.asarray(v["location"], float)[:3] for v in dyn.values()])
print(f"  location x [{locs[:,0].min():.1f}, {locs[:,0].max():.1f}]")
print(f"  location y [{locs[:,1].min():.1f}, {locs[:,1].max():.1f}]")
print(f"  location z [{locs[:,2].min():.1f}, {locs[:,2].max():.1f}]")
print("  前 3 个:")
for k, v in list(dyn.items())[:3]:
    print(f"    id={k} class={v['class']} location={np.round(v['location'][:3],2)} "
          f"extent={np.round(v['extent'],2)} center={np.round(np.asarray(v['center'])[:3],2)}")

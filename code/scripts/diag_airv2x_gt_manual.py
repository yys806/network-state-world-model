# -*- coding: utf-8 -*-
"""
手工复算：把 objects.pkl 的世界坐标目标，用 ego 的绝对雷达位姿投到 ego 系，
与官方 loader 给的 GT 对比。判断 GT 被压扁是 loader 的问题还是场景本身。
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
from opencood.utils.transformation_utils import x_to_world  # noqa: E402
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

# 直接用内部数据结构看 ego 是谁
db = ds.scenario_database[0]
cavs = [k for k in db if k != "ego"]
print("cav 列表:", cavs)
ego_cav = [k for k in cavs if db[k].get("ego")] or [cavs[0]]
print("ego 取:", ego_cav)
tkey = [k for k in db[cavs[0]].keys() if k != "ego"][0]
print("时间戳键:", tkey)

# 找 ego 的 metadata
for cav in cavs:
    info = db[cav][tkey]
    mp = info.get("metadata_path")
    if mp and cav == ego_cav[0]:
        print(f"\nego = {cav}, metadata = {mp}")
        meta = pickle.load(open(mp, "rb"))
        print("  agent_type =", meta.get("agent_type"))
        print("  ego_pos =", np.round(np.asarray(meta["odometry"]["ego_pos"], float), 2))
        print("  lidar_pose(rel) =", np.round(np.asarray(meta["lidar"]["lidar_pose"], float), 2))
        abs_pose = U.get_abs_world_pose(meta["lidar"]["lidar_pose"], meta["odometry"]["ego_pos"])
        print("  abs lidar pose =", np.round(np.asarray(abs_pose, float), 2))
        break

# 手工投影
objs_path = None
for cav in cavs:
    info = db[cav][tkey]
    o = info.get("objects")
    if o:
        objs_path = o[0] if isinstance(o, list) else o
        break
objs = pickle.load(open(objs_path, "rb"))
dyn = {k: v for k, v in objs.items() if v.get("class") in [1, 2, 3, 4, 5, 6]}
print(f"\n原始动态目标 {len(dyn)} 个")

T_ego_w = np.linalg.inv(x_to_world(abs_pose))
pts = []
for k, v in dyn.items():
    loc = np.asarray(v["location"], float)
    cen = np.asarray(v["center"], float)
    p6 = [loc[0] + cen[0], loc[1] + cen[1], loc[2] + cen[2], loc[3], loc[4], loc[5]]
    p = (T_ego_w @ np.array([p6[0], p6[1], p6[2], 1.0]))[:3]
    pts.append(p)
pts = np.array(pts)
print("\n=== 手工投影到 ego 系（全部动态目标）===")
print(f"  x [{pts[:,0].min():.1f}, {pts[:,0].max():.1f}]")
print(f"  y [{pts[:,1].min():.1f}, {pts[:,1].max():.1f}]")
print(f"  z [{pts[:,2].min():.1f}, {pts[:,2].max():.1f}]")

# 按官方窗口过滤
R = hypes["postprocess"]["anchor_args"]["cav_lidar_range"]
inwin = ((pts[:, 0] > R[0]) & (pts[:, 0] < R[3]) &
         (pts[:, 1] > R[1]) & (pts[:, 1] < R[4]) &
         (pts[:, 2] > R[2]) & (pts[:, 2] < R[5]))
print(f"\n  窗口 {R} 内 {inwin.sum()} / {len(pts)} 个")
if inwin.sum():
    q = pts[inwin]
    print(f"  窗内 x [{q[:,0].min():.1f}, {q[:,0].max():.1f}]")
    print(f"  窗内 y [{q[:,1].min():.1f}, {q[:,1].max():.1f}]")
    print(f"  窗内 z [{q[:,2].min():.1f}, {q[:,2].max():.1f}]")

# 官方 loader 的 GT
dl = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=ds.collate_batch_test, shuffle=False)
batch = next(iter(dl))
gt = np.asarray(batch["ego"]["object_bbx_center"]).reshape(-1, 7)
mask = np.asarray(batch["ego"]["object_bbx_mask"]).reshape(-1)
gv = gt[mask == 1]
print(f"\n=== 官方 loader GT（{len(gv)} 个）===")
print(f"  x [{gv[:,0].min():.1f}, {gv[:,0].max():.1f}]")
print(f"  y [{gv[:,1].min():.1f}, {gv[:,1].max():.1f}]")
print(f"  z [{gv[:,2].min():.1f}, {gv[:,2].max():.1f}]")

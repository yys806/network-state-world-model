# -*- coding: utf-8 -*-
"""诊断：为什么 GT 有 7-14 个但只预测 3-5 个？是模型漏检，还是 ego 选错/窗口裁掉。"""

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
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402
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


def dig(d, *keys, default="?"):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# 关键：看 cav_lidar_range 与各源类型（这个 config 里在 postprocess 下）
print("cav_lidar_range =", dig(hypes, "postprocess", "anchor_args", "cav_lidar_range"))
print("max_cav =", dig(hypes, "train_params", "max_cav"))
print("score_threshold =", dig(hypes, "postprocess", "target_args", "score_threshold"))
print("nms_thresh =", dig(hypes, "postprocess", "nms_thresh"))
print("max_num =", dig(hypes, "postprocess", "max_num"))
print("ego_type =", dig(hypes, "ego_type"))

ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(md, model, 16)
model.eval()
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

for i, batch in enumerate(dl):
    if i >= 2:
        break
    ego = batch["ego"]
    print(f"\n=== 帧 {i} ===")
    print("  ego 键:", [k for k in ego.keys() if not k.startswith("_")][:14])
    # 各 cav 的点云规模
    for k in sorted(ego.keys()):
        if k.startswith("cav") and isinstance(ego[k], dict):
            lid = ego[k].get("origin_lidar")
            n = np.asarray(lid).shape if lid is not None else None
            print(f"    {k}: 点云 {n}")
    # GT 数量与分数阈值
    gt = ego.get("object_bbx_center")
    mask = ego.get("object_bbx_mask")
    if gt is not None:
        g = np.asarray(gt); m = np.asarray(mask) if mask is not None else None
        print(f"  GT 框 {g.shape}, 有效 {int(m.sum()) if m is not None else '?'}")
        if m is not None:
            gv = g[m == 1]
            print(f"    有效 GT 的 z 范围 [{gv[:,2].min():.2f}, {gv[:,2].max():.2f}]")
            print(f"    有效 GT 的 x 范围 [{gv[:,0].min():.1f}, {gv[:,0].max():.1f}]")
            print(f"    有效 GT 的 y 范围 [{gv[:,1].min():.1f}, {gv[:,1].max():.1f}]")
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    pb, ps = out[0], out[1]
    if pb is not None and len(pb):
        s = common_utils.torch_tensor_to_numpy(ps)
        print(f"  预测 {len(pb)} 个，分数 [{s.min():.3f}, {s.max():.3f}]")
        P = common_utils.torch_tensor_to_numpy(pb)
        print(f"    预测 x [{P[:,0].min():.1f},{P[:,0].max():.1f}] "
              f"y [{P[:,1].min():.1f},{P[:,1].max():.1f}] "
              f"z [{P[:,2].min():.1f},{P[:,2].max():.1f}]")

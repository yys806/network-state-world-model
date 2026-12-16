# -*- coding: utf-8 -*-
"""诊断：官方权重在 mini 上到底输出了多少框，GT 各类有多少。"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)

import types
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils, inference_utils
from torch.utils.data import DataLoader

model_dir = sys.argv[1]
hypes = None
if hasattr(yaml_utils, "load_yaml_from_dir"):
    hypes = yaml_utils.load_yaml_from_dir(model_dir)
if hypes is None:
    import yaml
    with open(os.path.join(model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

# 与启动器同样的垫片：post_process 返回 7 项，调用方按 6 项解包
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

ds = build_dataset(hypes, visualize=False, train=False)
print("样本数", len(ds))

model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(model_dir, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

for i, batch in enumerate(dl):
    if i >= 2:
        break
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    print(f"\n=== 帧 {i}：返回 {len(out)} 项 ===")
    for j, o in enumerate(out):
        if isinstance(o, torch.Tensor):
            print(f"  [{j}] tensor {tuple(o.shape)}")
        elif isinstance(o, (list, np.ndarray)):
            print(f"  [{j}] {type(o).__name__} len={len(o)}")
        else:
            print(f"  [{j}] {type(o).__name__} {str(o)[:80]}")

    pb, ps, pl, gb, gcl, gtl = out[:6]
    n_pred = 0 if pb is None else len(pb)
    n_gt = 0 if gb is None else len(gb)
    print(f"\n  预测框 {n_pred} 个，GT 框 {n_gt} 个")
    if pb is not None and len(pb):
        p = pb.detach().cpu().numpy() if torch.is_tensor(pb) else np.asarray(pb)
        print(f"  预测中心 x[{p[:,0].min():.1f},{p[:,0].max():.1f}] "
              f"y[{p[:,1].min():.1f},{p[:,1].max():.1f}] z[{p[:,2].min():.1f},{p[:,2].max():.1f}]")
        print(f"  预测分数 前5 {np.sort(ps.detach().cpu().numpy())[-5:][::-1] if torch.is_tensor(ps) else ps[:5]}")
        if pl is not None:
            lab = pl.detach().cpu().numpy() if torch.is_tensor(pl) else np.asarray(pl)
            import collections
            print(f"  预测类别分布 {collections.Counter(lab.tolist())}")
    if gb is not None and len(gb):
        g = gb.detach().cpu().numpy() if torch.is_tensor(gb) else np.asarray(gb)
        print(f"  GT 中心 x[{g[:,0].min():.1f},{g[:,0].max():.1f}] "
              f"y[{g[:,1].min():.1f},{g[:,1].max():.1f}] z[{g[:,2].min():.1f},{g[:,2].max():.1f}]")
    if gcl is not None:
        print(f"  GT 类别列表类型 {type(gcl).__name__} 长度 {len(gcl) if hasattr(gcl,'__len__') else '?'}")
        try:
            import collections
            flat = gcl if isinstance(gcl, list) else gcl.tolist()
            print(f"  GT 类别分布 {collections.Counter(flat)}")
        except Exception as e:
            print("  类别解析失败", e)

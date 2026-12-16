# -*- coding: utf-8 -*-
"""0.6.6 低源数帧「仅 ego 恒为 0」定位：直接看框坐标。

对数据集第 IDX 帧（默认 12，低源数）分别跑 native 与 ego_only，打印：
  - 该帧 batch 里有哪些源、ego_id 是谁、ego 在第几位
  - GT 框的 (x, y, w, l, yaw)
  - ego_only 预测框的 (x, y, w, l, yaw, score)
  - 两者的两两 BEV IoU 最大值（看是整体偏移还是完全无关）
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

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
install()

IDX = int(os.environ.get("IDX", "12"))
MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
CUR = {"mode": "native"}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    CUR["xshape"] = tuple(x.shape)
    if CUR["mode"] == "ego_only":
        x2 = x.clone()
        if x.shape[0] > 1:
            x2[1:] = 0.0
        x = x2
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)


def boxes7(b):
    """(N,8,3) 角点 -> (N,5) x,y,w,l,yaw（取前 4 角点）。"""
    if b is None or len(b) == 0:
        return np.zeros((0, 5))
    a = np.asarray(b, dtype=float)
    xs, ys = a[:, :4, 0], a[:, :4, 1]
    w = xs.max(1) - xs.min(1)
    l = ys.max(1) - ys.min(1)
    cx, cy = xs.mean(1), ys.mean(1)
    v = a[:, 1, :2] - a[:, 0, :2]
    yaw = np.arctan2(v[:, 1], v[:, 0])
    return np.stack([cx, cy, w, l, yaw], 1)


def poly(b):
    cx, cy, w, l, yaw = b
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[-w / 2, -l / 2], [w / 2, -l / 2], [w / 2, l / 2], [-w / 2, l / 2]])
    return Polygon((pts @ np.array([[c, -s], [s, c]]).T) + [cx, cy])


for i, batch in enumerate(dl):
    if i != IDX:
        continue
    # 源信息
    rl = {}
    for t in ("vehicle", "rsu", "drone"):
        v = batch["ego"].get(t, {}).get("record_len", None)
        rl[t] = int(np.asarray(v.detach().cpu().numpy()).ravel()[0]) if v is not None else 0
    print(f"帧索引 {i}  源数 vehicle={rl['vehicle']} rsu={rl['rsu']} drone={rl['drone']}")
    for mode in ("native", "ego_only"):
        CUR["mode"] = mode
        with torch.no_grad():
            pb, ps, pl, gb, gcl, _ = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        print(f"\n=== {mode} ===  xshape={CUR.get('xshape')}")
        G = boxes7(gb)
        P = boxes7(pb)
        print(f"GT {len(G)} 个：")
        for k, b in enumerate(G[:12]):
            print(f"   gt{k}: x={b[0]:8.2f} y={b[1]:8.2f} w={b[2]:5.2f} l={b[3]:5.2f} yaw={np.degrees(b[4]):7.1f}")
        print(f"预测 {len(P)} 个：")
        for k, b in enumerate(P[:12]):
            sc = float(ps[k]) if ps is not None and k < len(ps) else float('nan')
            print(f"   pd{k}: x={b[0]:8.2f} y={b[1]:8.2f} w={b[2]:5.2f} l={b[3]:5.2f} yaw={np.degrees(b[4]):7.1f} score={sc:.3f}")
        if len(G) and len(P):
            gp = [poly(b) for b in G]
            pp = [poly(b) for b in P]
            M = np.zeros((len(P), len(G)))
            for a in range(len(P)):
                for c in range(len(G)):
                    inter = pp[a].intersection(gp[c]).area
                    uni = pp[a].union(gp[c]).area
                    M[a, c] = inter / uni if uni > 0 else 0.0
            print(f"最大 IoU（每个预测框对全部真值）：{np.round(M.max(1), 3).tolist()}")
            print(f"全局最大 IoU = {M.max():.4f}")
    break

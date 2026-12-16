# -*- coding: utf-8 -*-
"""0.6.7 用官方 IoU 口径复核单帧 ego_only 的 AP，判定 b3_diag 的 0.0000 是否为计算 bug。

上一版 bbox_offset_probe 的 poly() 有 bug：它先用角点算 x/y 跨度（已含 yaw 旋转），
又按 yaw 再旋转一次，导致 IoU 被低估（近似重合的两框只算出 0.67）。
本脚本改用官方 opencood.utils.common_utils.compute_iou（convert_format 后取前 4 角点建 2D 多边形），
并直接用 eval_utils_airv2x 的 caluclate_tp_fp / calculate_ap 算 AP。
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
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402
from opencood.utils.common_utils import compute_iou, convert_format  # noqa: E402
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
THRS = [0.30, 0.50, 0.70]
CUR = {"mode": "native"}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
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
from torch.utils.data import Subset  # noqa: E402
dl = DataLoader(Subset(ds, [IDX]), batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

for i, batch in enumerate(dl):
    for mode in ("native", "ego_only"):
        CUR["mode"] = mode
        with torch.no_grad():
            pb, ps, pl, gb, gcl, _ = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        print(f"\n===== {mode} =====")
        print(f"预测 {0 if pb is None else len(pb)} 个，GT {0 if gb is None else len(gb)} 个")
        if pb is not None and len(pb) and gb is not None and len(gb):
            P = convert_format(np.asarray(pb))
            G = convert_format(np.asarray(gb))
            iou = np.stack([compute_iou(p, G) for p in P])
            print(f"官方 compute_iou 最大每行: {np.round(iou.max(1), 3).tolist()}")
            print(f"全局最大 IoU = {iou.max():.4f}")
            print(f"IoU>=0.5 的对数 = {int((iou >= 0.5).sum())}")
        st = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    st[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, st, t)
        for t in THRS:
            ap, _, _ = EV.calculate_ap(st, t, False)
            ap_g, _, _ = EV.calculate_ap(st, t, True)
            print(f"  AP@{t:.1f}: 逐帧拼接={float(ap):.4f}   全局排序={float(ap_g):.4f}   "
                  f"gt={st[t]['gt']} tp数={sum(st[t]['tp'])} fp数={sum(st[t]['fp'])}")
    break

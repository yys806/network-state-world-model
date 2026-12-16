# -*- coding: utf-8 -*-
"""0.8.2 追因：为什么 sigmoid 后 max 恒高？逐通道看。

假设：cls_head 的 14 通道里有背景通道（或某个通道）在几乎所有位置都高，
      `sigmoid().max(dim=1)` 取全通道最大值，于是掩码恒为 1。
若成立：官方 Communication 的阈值裁剪在 eval 下是空操作，且这不是我们改坏的。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import json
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
from torch.utils.data import DataLoader, Subset  # noqa: E402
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

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_channel_probe.json")
CAP = {}
_fuse = W.Where2comm.forward


def _cap(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if "psm" not in CAP and psm_single is not None:
        CAP["psm"] = psm_single.detach().cpu().clone()
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _cap

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()
dl = DataLoader(Subset(ds, [0]), batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
for batch in dl:
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    break

psm = CAP["psm"].float()
C = psm.shape[1]
print(f"psm 形状 {tuple(psm.shape)}，共 {C} 通道\n")
print(f"{'通道':>4} {'raw均值':>9} {'raw最小':>9} {'sigmoid均值':>12} {'>0.01比例':>10}")
per = []
for c in range(C):
    ch = psm[:, c]
    sm = ch.sigmoid()
    frac = float((sm > 0.01).float().mean())
    per.append({"ch": c, "raw_mean": round(float(ch.mean()), 3),
                "raw_min": round(float(ch.min()), 3),
                "sig_mean": round(float(sm.mean()), 4),
                "frac_gt_thr": round(frac, 4)})
    print(f"{c:>4} {ch.mean():9.3f} {ch.min():9.3f} {sm.mean():12.4f} {frac:10.4f}")

print("\n=== 若把背景通道 0 排除，掩码会怎样 ===")
sm_all = psm.sigmoid().max(dim=1, keepdim=True)[0]
sm_fg = psm[:, 1:].sigmoid().max(dim=1, keepdim=True)[0]
print(f"含全通道 max：>0.01 比例 = {float((sm_all > 0.01).float().mean()):.4f}，均值 {float(sm_all.mean()):.4f}")
print(f"仅前景通道 max：>0.01 比例 = {float((sm_fg > 0.01).float().mean()):.4f}，均值 {float(sm_fg.mean()):.4f}")

res = {"psm_shape": list(psm.shape), "per_channel": per,
       "mask_frac_all_channels": float((sm_all > 0.01).float().mean()),
       "mask_frac_foreground_only": float((sm_fg > 0.01).float().mean()),
       "sig_mean_all": float(sm_all.mean()), "sig_mean_fg": float(sm_fg.mean())}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

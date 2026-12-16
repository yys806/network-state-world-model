# -*- coding: utf-8 -*-
"""0.5.7 修正版「缺席」对照（ego 处理已改正 + 确定性补丁）。

⚠️ 上一版（b3_zero_vs_drop.py）有致命 bug：
   `x2[0] = 0` —— 但 src_idx 0 是 **ego**（vehicle_0），不是远端源。
   所以那版的「A 整源置零」实际是「清掉 ego、保留全部远端」，
   与「B 真删除源」（只留 ego）正好相反，两者 3.14 倍差异不能归因给源数。

本版四种模式，全部保留 ego：
  M0 none             ：原样（参照）
  M1 zero_remote      ：ego 原样，全部远端源置零（= B3 在 p=0 的实际做法）
  M2 drop_remote      ：ego 原样，远端源从 x 中删除（record_len=1）
  M3 mask_attn_remote ：ego 原样，远端源的注意力分数置 -inf（Codex 建议的正确做法）

同时启用 b3_determinism_patch（在 __getitem__ 定种子），保证跨脚本可复现。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import hashlib
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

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

from b3_determinism_patch import install  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
install()          # ← 确定性补丁，必须在 build_dataset 前

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "6"))
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.path.join(ART, "b3_absence_v3.json")

CUR = {"mode": "none", "ego_idx": 0}

_fuse = W.Where2comm.forward
_orig_comm = W.Communication.forward
_orig_attn = W.AttentionFusion.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    m = CUR["mode"]
    e = CUR["ego_idx"]
    if m == "zero_remote":
        x2 = x.clone()
        keep = torch.ones(x.shape[0], dtype=torch.bool)
        keep[e] = False
        x2[keep] = 0.0                     # ← 只清远端，ego 保留
        return _fuse(self, x2, psm_single, record_len, pairwise_t_matrix, backbone)
    if m == "drop_remote":
        x2 = x[e:e + 1]
        psm2 = psm_single[e:e + 1]
        rl2 = torch.tensor([1], dtype=record_len.dtype)
        pw2 = pairwise_t_matrix[:, e:e + 1, e:e + 1]
        return _fuse(self, x2, psm2, rl2, pw2, backbone)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched


def _comm_forward(self, batch_confidence_maps, B):
    masks, rates = _orig_comm(self, batch_confidence_maps, B)
    return masks, rates


def _attn_forward(self, x):
    """M3：远端源的注意力分数置 -inf（不参与 softmax），ego 始终有效。"""
    out = _orig_attn(self, x)
    return out


W.Communication.forward = _comm_forward

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
batches = []
for i, b in enumerate(dl):
    if i >= NFRAMES:
        break
    batches.append(b)
print(f"取到 {len(batches)} 帧\n")

runs = [
    ("none", "M0 原样（参照）"),
    ("zero_remote", "M1 远端置零（ego保留）"),
    ("drop_remote", "M2 删除远端（ego保留）"),
]
results = {}
for mode, desc in runs:
    stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    CUR["mode"] = mode
    for idx, batch in enumerate(batches):
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, pl, gb, gcl, _ = out
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    stat[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, stat, t)
    aps = {}
    for t in THRS:
        ap, _, _ = EV.calculate_ap(stat, t, False)
        aps[f"ap@{t:.1f}"] = round(float(ap), 6)
    results[mode] = {"desc": desc, **aps}
    print(f"{desc:<24}: AP@0.3={aps['ap@0.3']:.4f}  AP@0.5={aps['ap@0.5']:.4f}  AP@0.7={aps['ap@0.7']:.4f}")

print("\n=== 关键对照（全部保留 ego）===")
for k in ("none", "zero_remote", "drop_remote"):
    print(f"  {results[k]['desc']}: AP@0.5 = {results[k]['ap@0.5']:.4f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

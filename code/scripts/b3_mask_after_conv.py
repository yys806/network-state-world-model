# -*- coding: utf-8 -*-
"""0.5.4 「没发送」的三种实现对比 + 物理正确性判定。

已知（0.5.2 实测，48 帧集前 6 帧）：
  全量融合       AP@0.5 = 0.4273
  整源置零(A)    AP@0.5 = 0.3596   ← B3 现行做法
  真删除源(B)    AP@0.5 = 0.1144

两种「没有远端信息」的表示差 3 倍，必须定出哪个是物理正确的。

第三种（C，Claude 建议）：**卷积之后**置零。
  依据：Where2comm 训练时就是 `x = backbone.blocks[0](x)` 之后 `x = x * communication_masks`，
  即在卷积后置零。所以「没发送」应在同一层实现，才是训练分布内的输入。
  实现：把我们的块掩码 AND 进 communication_masks。

本轮对比：
  C 的 p=0（全部置零）应与 A 不同，并检查它落在 A 与 B 之间的哪里。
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

from b3_core import BLK  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "6"))
THRS = [0.30, 0.50, 0.70]
SEED_BASE = 20261121
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.path.join(ART, "b3_mask_after_conv.json")

# 用「整源全不发」和「整源全发」两种极端来比三种实现
CUR = {"mode": "none", "send_all": True}

_fuse = W.Where2comm.forward
_orig_comm = W.Communication.forward


def _make_mask_like(x, send_all):
    """按 x 的 (N,C,H,W) 造逐源空间掩码：send_all=True 全 1，否则全 0（整源不发）。"""
    N, C, H, Wd = x.shape
    v = 1.0 if send_all else 0.0
    return torch.full((N, 1, H, Wd), v, dtype=x.dtype, device=x.device)


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    mode = CUR["mode"]
    if mode == "zero_before":
        x2 = x.clone()
        x2[0] = 0.0
        return _fuse(self, x2, psm_single, record_len, pairwise_t_matrix, backbone)
    if mode == "drop_source":
        x2 = x[0:1]
        psm2 = psm_single[0:1]
        rl2 = torch.tensor([1], dtype=record_len.dtype)
        pw2 = pairwise_t_matrix[:, 0:1, 0:1]
        return _fuse(self, x2, psm2, rl2, pw2, backbone)
    if mode == "mask_after_conv":
        # 把发送掩码 AND 进 communication_masks（卷积之后生效）
        # 通过类级 patch 实现（不能把普通函数赋给 nn.Module 属性）
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

# C 模式：类级 patch Communication.forward，把「未发送」掩码 AND 进 communication_masks
_orig_comm_forward = W.Communication.forward


def _comm_forward(self, batch_confidence_maps, B):
    masks, rates = _orig_comm_forward(self, batch_confidence_maps, B)
    if CUR["mode"] != "mask_after_conv":
        return masks, rates
    # 官方原生已把 ego（第 0 行）设为全 1，这里只清远端源，保留 ego
    v = 1.0 if CUR.get("send_all", True) else 0.0
    m2 = masks.clone()
    if m2.shape[0] > 1:
        m2[1:] = m2[1:] * v
    return m2, rates


W.Communication.forward = _comm_forward

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
batches = []
for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    batches.append(batch)
print(f"取到 {len(batches)} 帧\n")

runs = [
    ("none", None, "全量（参照）"),
    ("mask_after_conv", False, "C 卷积后置零（保留 ego）"),
    ("mask_after_conv", True, "C 对照（全发）"),
]
results = {}
for mode, send_all, desc in runs:
    stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    CUR["mode"] = mode
    if send_all is not None:
        CUR["send_all"] = send_all
    for idx, batch in enumerate(batches):
        np.random.seed(SEED_BASE + idx)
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
    print(f"{desc:<22}: AP@0.3={aps['ap@0.3']:.4f}  AP@0.5={aps['ap@0.5']:.4f}  AP@0.7={aps['ap@0.7']:.4f}")

print("\n=== 三种「不发」实现的 AP@0.5 ===")
for k in ("zero_before", "drop_source", "mask_after_conv"):
    print(f"  {results[k]['desc']}: {results[k]['ap@0.5']:.4f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

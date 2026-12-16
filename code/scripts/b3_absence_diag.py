# -*- coding: utf-8 -*-
"""0.5.6 诊断（Claude 评审）：核对 0.5.4 三种实现的索引与掩码。

原 0.5.4 文档： 「没发送」的三种实现对比 + 物理正确性判定。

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
OUT = os.path.join(ART, "b3_absence_diag.json")

# 用「整源全不发」和「整源全发」两种极端来比三种实现

CUR = {"mode": "none"}
LOG = []
_fuse = W.Where2comm.forward
_orig_comm = W.Communication.forward
_orig_att = W.AttentionFusion.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    m = CUR["mode"]
    LOG.append({"mode": m, "N": int(x.shape[0]), "record_len": record_len.tolist(),
                "row_l2": [float(v) for v in x.flatten(1).norm(dim=1)]})
    if m == "A_script_zero_idx0":          # 0.5.4 脚本原样：x2[0]=0
        x2 = x.clone(); x2[0] = 0.0
        return _fuse(self, x2, psm_single, record_len, pairwise_t_matrix, backbone)
    if m == "A_b3_zero_remote_before":     # B3 现行语义：ego 保留，远端卷积前置零
        x2 = x.clone(); x2[1:] = 0.0
        return _fuse(self, x2, psm_single, record_len, pairwise_t_matrix, backbone)
    if m == "B_drop":
        return _fuse(self, x[0:1], psm_single[0:1], torch.tensor([1], dtype=record_len.dtype),
                     pairwise_t_matrix[:, 0:1, 0:1], backbone)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


def _comm(self, maps, B):
    masks, rates = _orig_comm(self, maps, B)
    m = CUR["mode"]
    if m in ("C_remote_after_conv", "C_ego_after_conv"):
        masks = masks.clone()
        if m == "C_remote_after_conv":
            masks[1:] = 0.0
        else:
            masks[0] = 0.0
    LOG.append({"mode": m, "mask_shape": list(masks.shape),
                "mask_mean_per_src": [float(v) for v in masks.flatten(1).mean(1)]})
    return masks, rates


def _att(self, x):
    out = _orig_att(self, x)
    LOG.append({"mode": CUR["mode"], "att_in_rows": int(x.shape[0]), "hw": list(x.shape[-2:]),
                "in_row_l2": [round(float(v), 2) for v in x.flatten(1).norm(dim=1)],
                "out_l2": float(out.norm()), "ego_in_l2": float(x[0].norm())})
    return out


W.Where2comm.forward = _patched
W.Communication.forward = _comm
W.AttentionFusion.forward = _att

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
print("ego_type =", hypes.get("model", {}).get("args", {}).get("ego_type"))
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()
print("fusion_net.training =", model.fusion_net.training,
      " comm.training =", model.fusion_net.naive_communication.training)

dl = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=ds.collate_batch_test, shuffle=False)
batches = []
for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    batches.append(batch)
b0 = batches[0]["ego"]
for t in ("vehicle", "rsu", "drone"):
    rl = b0.get(t, {}).get("record_len", None)
    print(f"frame0 {t}.record_len =", None if rl is None else rl.tolist())

modes = ["none", "A_script_zero_idx0", "A_b3_zero_remote_before", "B_drop",
         "C_remote_after_conv", "C_ego_after_conv"]
results = {}
for mode in modes:
    stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    CUR["mode"] = mode
    npred = 0
    for idx, batch in enumerate(batches):
        np.random.seed(SEED_BASE + idx)
        LOG.clear()
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        if idx == 0:
            for e in LOG:
                print("  ", json.dumps(e, ensure_ascii=False)[:400])
        pb, ps, pl, gb, gcl, _ = out
        npred += 0 if pb is None else len(pb)
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    stat[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, stat, t)
    aps = {f"ap@{t:.1f}": round(float(EV.calculate_ap(stat, t, False)[0]), 6) for t in THRS}
    results[mode] = {**aps, "n_pred_total": npred}
    print(f"{mode:<26} AP@0.3={aps['ap@0.3']:.4f} AP@0.5={aps['ap@0.5']:.4f} AP@0.7={aps['ap@0.7']:.4f} n_pred={npred}\n")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("已写", OUT)

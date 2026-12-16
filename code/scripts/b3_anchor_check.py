# -*- coding: utf-8 -*-
"""0.4.1 锚点对照：p=1.00 时把 ego 也量化，看是否与 0.2.8 的 int8_blk 逐位相同。

GPT 裁定 Q1 选 C：正式曲线保留 ego FP32，另报 ego INT8 的 p=1.00 对照。
若 ego 量化后三个阈值与 0.2.8 全部一致，就证明 @0.7 的差异确实只来自 ego 量化。

对照组（0.2.8 官方逐帧排序 int8_blk）：AP@0.3=0.293269, AP@0.5=0.231527, AP@0.7=0.026994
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
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

from b3_core import BLK, build_ledger, qdq_block  # noqa: E402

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
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.path.join(ART, "b3_anchor.json")
REF = {"ap@0.3": 0.293269, "ap@0.5": 0.231527, "ap@0.7": 0.026994}

CUR = {"mode": None}

_fuse = W.Where2comm.forward


def _recon_all_quant(x):
    """B2 的口径：对全部源（含 ego）逐块量化→解量化。"""
    X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    N, C, H, Wd = X.shape
    out = np.zeros_like(X)
    for s in range(N):
        for r0 in range(0, H, BLK):
            for c0 in range(0, Wd, BLK):
                hh, ww = min(BLK, H - r0), min(BLK, Wd - c0)
                p = X[s, :, r0:r0 + hh, c0:c0 + ww]
                q, _ = qdq_block(p)
                out[s, :, r0:r0 + hh, c0:c0 + ww] = q
    return torch.from_numpy(out) if hasattr(x, "detach") else out


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["mode"] == "all_quant":
        x = _recon_all_quant(x)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

CUR["mode"] = "all_quant"
print("跑对照：全部源（含 ego）逐块量化\n")
for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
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
    print(f"  帧{i} 完成")

res = {}
print("\n=== 锚点对照（ego 也量化）vs 0.2.8 int8_blk ===")
for t in THRS:
    ap, _, _ = EV.calculate_ap(stat, t, False)
    key = f"ap@{t:.1f}"
    d = float(ap) - REF[key]
    res[key] = {"b3_ego_quant": round(float(ap), 6), "ref_0.2.8": REF[key],
                "diff": round(d, 6), "match": abs(d) < 1e-6}
    print(f"  {key}: {float(ap):.6f}  vs  {REF[key]:.6f}  差 {d:+.6f}  {'一致' if abs(d)<1e-6 else '不一致'}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

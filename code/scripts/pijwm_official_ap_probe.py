# -*- coding: utf-8 -*-
"""官方管线对照：原始特征、不筛源、走官方 caluclate_tp_fp + calculate_ap。

目的：把「我们 36.9」和「论文 44.8」的差拆开——这一组代表「官方管线 + 我们的 12 帧」。
不经块级重建、不按通信距离筛源，其余（权重、配置、后处理、AP 函数）全用官方。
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
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EU  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "12"))

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()
dl = DataLoader(ds, batch_size=1, num_workers=0, shuffle=False,
                collate_fn=ds.collate_batch_test, drop_last=False)

THRS = [0.3, 0.5, 0.7]
stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}

n = 0
for batch in dl:
    if n >= NFRAMES:
        break
    with torch.no_grad():
        pred = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    pb, ps, pl, gb, gcl, gtl = pred
    nsrc = pb.shape[0] if pb is not None else 0
    try:
        ego = batch.get("ego", {})
        n_src = len(ego["origin_lidar"]) if isinstance(ego, dict) and "origin_lidar" in ego else "?"
    except Exception:
        n_src = "?"
    for t in THRS:
        EU.caluclate_tp_fp(pb, ps, gb, stat, t)
    print(f"frame {n}: 源数={n_src} 预测框={nsrc} "
          f"真值={gb.shape[0] if gb is not None else 0}", flush=True)
    n += 1

print("=== 总计 ===", flush=True)
for t in THRS:
    tp = sum(stat[t]["tp"]); fp = sum(stat[t]["fp"])
    ap_f, _, _ = EU.calculate_ap({t: dict(stat[t])}, t, False)
    ap_g, _, _ = EU.calculate_ap({t: dict(stat[t])}, t, True)
    print(f"@{t}: TP={tp} FP={fp} GT={stat[t]['gt']} "
          f"精度={tp/max(tp+fp,1):.3f} 召回={tp/max(stat[t]['gt'],1):.3f} "
          f"AP(帧序)={ap_f:.4f} AP(全局排序)={ap_g:.4f}", flush=True)

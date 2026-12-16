# -*- coding: utf-8 -*-
"""0.5.2 判定「置零」 vs 「真删除源」：哪个才是物理上的『没发送』。

背景（Claude Opus 评审，已实测）：
  - 融合入口置零后，零块仍要过 backbone.blocks[0]，全零输入出来 16/64 通道非零
    （per_pixel_l2_mean 0.893）→ 未发送的块变成了「假特征」
  - 而 E33 记录「只发自车」AP@0.5 = 0.2015，B3 的 p=0 却是 0.0000，差得离谱

三种实现对比（同一批帧）：
  A. zero_before   ：把非 ego 源整源置零，保留 record_len（= B3 现在的做法）
  B. drop_source   ：把非 ego 源从 x 里删掉，record_len=[1]，pairwise 取 [0:1,0:1]
                     （物理上最接近「这个源根本没参与」）
  C. unfused       ：完全不融合，只用 ego 自己的输出（作为参照上限）

判据（跑前写死）：
  若 B 的 AP@0.5 明显高于 A，则 A 是实现工件，B3 的 p=0 及整条曲线都要重做。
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
OUT = os.path.join(ART, "b3_zero_vs_drop.json")

CUR = {"mode": "none", "ego": 0}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    mode = CUR["mode"]
    if mode == "zero_before":
        # A：整源置零，保留结构（B3 现行做法）
        x2 = x.clone()
        x2[0] = 0.0
        return _fuse(self, x2, psm_single, record_len, pairwise_t_matrix, backbone)
    if mode == "drop_source":
        # B：删掉非 ego 源，只留 ego；record_len=[1]，pairwise 取 [0:1,0:1]
        x2 = x[0:1]
        psm2 = psm_single[0:1]
        rl2 = torch.tensor([1], dtype=record_len.dtype)
        pw2 = pairwise_t_matrix[:, 0:1, 0:1]
        return _fuse(self, x2, psm2, rl2, pw2, backbone)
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
batches = []
for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    batches.append(batch)
print(f"取到 {len(batches)} 帧\n")

results = {}
for mode in ("none", "zero_before", "drop_source"):
    stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    CUR["mode"] = mode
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
    results[mode] = aps
    print(f"{mode:>12}: AP@0.3={aps['ap@0.3']:.4f}  AP@0.5={aps['ap@0.5']:.4f}  AP@0.7={aps['ap@0.7']:.4f}")

print("\n=== 判定 ===")
a = results["zero_before"]["ap@0.5"]
b = results["drop_source"]["ap@0.5"]
print(f"整源置零(A) AP@0.5 = {a:.4f}")
print(f"真删除源(B) AP@0.5 = {b:.4f}")
print(f"差 = {b - a:+.4f}")
if b - a > 0.02:
    print("→ **A 是实现工件**：置零让未发送的源变成假特征，B3 曲线需按 B 重做")
else:
    print("→ 两者接近：置零不是主要问题，B3 曲线方向可信")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"results": results, "note": "none=全量; zero_before=B3现行; drop_source=真删除"}, f,
              ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

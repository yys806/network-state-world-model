# -*- coding: utf-8 -*-
"""0.3.3 验证：14 通道该按 anchor-major 还是 class-major 拆分。

假设：
  H1（官方推理实现）：class-major → view(B, C=7, A=2, H, W)，最后 argmax 在 C 上
  H2（若训练是 anchor-major）：anchor-major → view(B, A=2, C=7, H, W)

判据（跑前写死）：
  用同一批预测框位置（取自官方 H1 路径），只把类别标签换成两种拆分各自 argmax 的结果，
  分别算按类 AP@0.5 与类别一致率。哪个明显更高，哪个就是训练时的真实排列。

注意：本脚本不改推理流程，只读 raw psm 输出重算标签；框位置两种假设下完全相同，
      所以差异只可能来自类别标签。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import json
import os
import sys
import types
from collections import Counter

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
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
from opencood.utils import common_utils  # noqa: E402

_IFD.post_process = (lambda orig: (lambda self, d, o: (
    lambda r: (r[0], r[1], r[2], r[4], r[5], r[6]) if isinstance(r, tuple) and len(r) == 7 else r
)(orig(self, d, o))))(_IFD.post_process)

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
N = int(os.environ.get("NFRAMES", "6"))

# 拦截 raw output_dict，保存 psm/obj/rm 与 mask 所需信息
CAPTURED = []
_fuse = W.Where2comm.forward


def _patched(self, *a, **k):
    out = _fuse(self, *a, **k)
    CAPTURED.append(out)
    return out


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

print("=== 检查 output_dict 里有什么 ===")
for i, batch in enumerate(dl):
    if i >= 1:
        break
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
print(f"捕获 forward 返回值类型: {type(CAPTURED[0]) if CAPTURED else '空'}")
if CAPTURED and isinstance(CAPTURED[0], dict):
    print(f"键: {list(CAPTURED[0].keys())[:20]}")
if CAPTURED and isinstance(CAPTURED[0], (tuple, list)):
    print(f"元组长度 {len(CAPTURED[0])}，元素类型 {[type(x).__name__ for x in CAPTURED[0]]}")

rep = {"note": "见输出日志", "captured_type": str(type(CAPTURED[0]).__name__) if CAPTURED else "空"}
with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/channel_layout_peek.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print("已写 channel_layout_peek.json（本轮只做结构探查）")

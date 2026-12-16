# -*- coding: utf-8 -*-
"""0.2.10 类别映射核实：GT class 与模型输出 pred_labels 各自取值是多少。

GPT 要求：不凭「偏移 +1」直接改评估，要先核实标签语义是否一一对应。
本脚本只读，不改任何东西。

输出：
  - GT 每帧的类别标签取值分布
  - 模型 pred_labels 的取值分布
  - 两者集合是否一致、差多少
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
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

ap = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
N = int(os.environ.get("NFRAMES", "6"))

with open(os.path.join(ap, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(ap, model, 16)
model.eval()

gt_cnt, pred_cnt = Counter(), Counter()
pl_len_gt, pl_len_pred = Counter(), Counter()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

for i, batch in enumerate(dl):
    if i >= N:
        break
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    pb, ps, pl, gb, gcl, _ = out
    if gcl is not None:
        for c in (gcl if isinstance(gcl, (list, tuple)) else [gcl]):
            gt_cnt[int(c)] += 1
        pl_len_gt[len(gcl) if hasattr(gcl, "__len__") else 1] += 1
    if pl is not None and len(pl) > 0:
        arr = pl.detach().cpu().numpy() if hasattr(pl, "detach") else np.asarray(pl)
        for c in np.asarray(arr).ravel():
            pred_cnt[int(c)] += 1
    if pb is not None:
        pl_len_pred[len(pb)] += 1

print("=== GT 类别标签分布 ===")
for k in sorted(gt_cnt):
    print(f"  class {k}: {gt_cnt[k]} 个框")
print(f"  GT 类别取值集合：{sorted(gt_cnt)}")
print(f"  每帧 GT 框数分布：{dict(sorted(pl_len_gt.items()))}")

print("\n=== 模型预测类别标签分布 ===")
for k in sorted(pred_cnt):
    print(f"  class {k}: {pred_cnt[k]} 个框")
print(f"  预测类别取值集合：{sorted(pred_cnt)}")
print(f"  每帧预测框数分布：{dict(sorted(pl_len_pred.items()))}")

print(f"\n=== 判定 ===")
print(f"GT 集合   = {sorted(gt_cnt)}")
print(f"预测集合 = {sorted(pred_cnt)}")
inter = set(gt_cnt) & set(pred_cnt)
print(f"交集 = {sorted(inter)}｜GT 独有 = {sorted(set(gt_cnt)-set(pred_cnt))}｜预测独有 = {sorted(set(pred_cnt)-set(gt_cnt))}")
print(f"num_class = {hypes.get('model', {}).get('args', {}).get('num_class', '未取到')}")

rep = {
    "model_dir": ap,
    "gt_class_counts": {str(k): v for k, v in sorted(gt_cnt.items())},
    "pred_class_counts": {str(k): v for k, v in sorted(pred_cnt.items())},
    "gt_set": sorted(gt_cnt),
    "pred_set": sorted(pred_cnt),
    "intersection": sorted(inter),
    "gt_only": sorted(set(gt_cnt) - set(pred_cnt)),
    "pred_only": sorted(set(pred_cnt) - set(gt_cnt)),
    "gt_boxes_per_frame": {str(k): v for k, v in sorted(pl_len_gt.items())},
    "pred_boxes_per_frame": {str(k): v for k, v in sorted(pl_len_pred.items())},
}
with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/class_mapping.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print("\n已写 class_mapping.json")

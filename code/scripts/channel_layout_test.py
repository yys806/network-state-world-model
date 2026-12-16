# -*- coding: utf-8 -*-
"""0.3.2 实证：14 通道按 anchor-major 还是 class-major 拆，哪个类别更准。

背景（代码已确证，待实测确认）：
  训练 point_pillar_loss_multiclass.py：
    cls_preds = psm.permute(0,2,3,1)  -> [B,H,W,14]
    one_hot_targets [B,H,W,A,C] -> view(B,H,W,-1) -> 通道序 = a0c0..a0c6, a1c0..a1c6（anchor-major）
  推理 voxel_postprocessor.py：
    psm.view(B, C=7, A=2, H, W) -> 通道序被解读为 c*A+a（class-major）

若两边真不一致，则官方推理给出的类别标签是错位的。

做法：抓一次 raw psm，用两种排列各自算 argmax，与 GT 做一对一匹配后比类别一致率。
框位置不变（都用官方路径的框），只换类别标签，所以差异只来自类别。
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

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
N = int(os.environ.get("NFRAMES", "6"))
OUT = "/mnt/d/shen/PKU/PIJWM/code/artifacts/channel_layout_test.json"

# 直接接管模型的 forward，拿到 output_dict（含 psm/obj/rm）
from opencood.models import airv2x_where2com as M  # noqa: E402

_orig_forward = M.Airv2xWhere2com.forward
CAP = {}


def _fwd(self, data_dict):
    out = _orig_forward(self, data_dict)
    CAP["out"] = out
    CAP["data"] = data_dict
    return out


M.Airv2xWhere2com.forward = _fwd

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

C = int(hypes["model"]["args"]["num_class"])       # 7
A = int(hypes["model"]["args"]["anchor_number"])   # 2
print(f"num_class={C}  anchor_number={A}  cls_head 通道={C*A}")

agree = {"official": [], "anchor_major": []}
dist = {"official": Counter(), "anchor_major": Counter()}
gt_dist = Counter()
frames_done = 0

for i, batch in enumerate(dl):
    if i >= N:
        break
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    pb, ps, pl, gb, gcl, _ = out
    od = CAP.get("out")
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0 or not isinstance(od, dict):
        continue
    # 兼容两种：顶层直接是 {psm,...}，或按 agent 名嵌套
    if "psm" in od:
        node = od
    else:
        k = next((k for k, v in od.items() if isinstance(v, dict) and "psm" in v), None)
        if k is None:
            print(f"帧 {i}: 找不到 psm，顶层键={list(od.keys())}")
            continue
        node = od[k]

    psm = node["psm"]        # [1, C*A, H, W]
    obj = node.get("obj")
    B, AC, H, W = psm.shape

    # 官方路径：class-major
    p_cls = torch.sigmoid(psm.view(B, C, A, H, W)).permute(0, 3, 4, 2, 1).contiguous()
    p_cls = p_cls.view(1, -1, C)[:, :, 1:]                    # 去背景
    lab_official = p_cls.argmax(-1).view(-1) + 1              # 1..C-1

    # 假设 anchor-major
    p_anc = torch.sigmoid(psm.view(B, A, C, H, W)).permute(0, 3, 4, 1, 2).contiguous()
    p_anc = p_anc.view(1, -1, C)[:, :, 1:]
    lab_anchor = p_anc.argmax(-1).view(-1) + 1

    # 用官方的 mask/框顺序去取对应位置的标签
    if obj is not None:
        objp = torch.sigmoid(obj.permute(0, 2, 3, 1).contiguous()).view(1, -1)
        obj_thresh = float(hypes["postprocess"]["target_args"]["obj_threshold"])
        mask = (objp[0] > obj_thresh)
        n_keep = int(mask.sum())
        lab_official = lab_official[mask][:n_keep]
        lab_anchor = lab_anchor[mask][:n_keep]
    else:
        n_keep = min(len(lab_official), len(pb))
        lab_official = lab_official[:n_keep]
        lab_anchor = lab_anchor[:n_keep]

    P = common_utils.torch_tensor_to_numpy(pb)
    G = common_utils.torch_tensor_to_numpy(gb)
    GL = np.asarray(gcl).ravel()
    dp = list(common_utils.convert_format(P))
    gp = list(common_utils.convert_format(G))
    Mx = np.zeros((len(P), len(G)))
    for a in range(len(P)):
        for b in range(len(G)):
            Mx[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])

    for b in range(len(G)):
        gt_dist[int(GL[b])] += 1

    # 一对一：按分数降序配
    used = set()
    order = np.argsort(-np.asarray(ps))
    for a in order:
        b = int(np.argmax(Mx[a]))
        if Mx[a, b] < 0.5 or b in used:
            continue
        used.add(b)
        gc = int(GL[b])
        for name, labs in (("official", lab_official), ("anchor_major", lab_anchor)):
            if a < len(labs):
                pc_ = int(labs[a])
                dist[name][pc_] += 1
                agree[name].append(1 if pc_ == gc else 0)
    frames_done += 1

print(f"\n完成 {frames_done} 帧")
print(f"\n=== GT 类别分布 ===\n  {dict(sorted(gt_dist.items()))}")
for name in ("official", "anchor_major"):
    n = len(agree[name])
    acc = float(np.mean(agree[name])) if n else 0.0
    print(f"\n=== {name} 路径 ===")
    print(f"  预测类别分布: {dict(sorted(dist[name].items()))}")
    print(f"  匹配对数 {n}｜类别一致率 {acc:.3f}")

rep = {
    "C": C, "A": A, "frames": frames_done,
    "gt_dist": {str(k): v for k, v in sorted(gt_dist.items())},
    "official": {"dist": {str(k): v for k, v in sorted(dist["official"].items())},
                 "n_pairs": len(agree["official"]),
                 "class_agree": round(float(np.mean(agree["official"])), 4) if agree["official"] else 0.0},
    "anchor_major": {"dist": {str(k): v for k, v in sorted(dist["anchor_major"].items())},
                     "n_pairs": len(agree["anchor_major"]),
                     "class_agree": round(float(np.mean(agree["anchor_major"])), 4) if agree["anchor_major"] else 0.0},
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

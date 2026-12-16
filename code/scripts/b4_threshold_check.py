# -*- coding: utf-8 -*-
"""0.8.2 追问：为什么扰动未到源的 psm 后，其掩码差仍是 0？

怀疑：Communication 用 threshold=0.01 对 sigmoid 后的图取 torch.where(map>0.01, 1, 0)。
     若 psm 是标准正态，sigmoid 后几乎全 > 0.5 >> 0.01，掩码恒为 1，阈值根本不筛东西。
验证：统计真实推理时 psm 的分布、sigmoid 后的分布、掩码的非零比例。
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
from opencood.tools import train_utils  # noqa: E402
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_threshold_check.json")

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

fuse = None
for _n, m in model.named_modules():
    if isinstance(m, W.Where2comm):
        fuse = m
        break
comm = fuse.naive_communication
print(f"Communication 模块：threshold={comm.threshold}  smooth={comm.smooth}  training={comm.training}")

res = {"threshold": float(comm.threshold), "smooth": bool(comm.smooth)}

torch.manual_seed(0)
L = 5
# 情形 1：标准正态 psm（我刚才测试用的）
for name, psm in (
    ("标准正态", torch.randn(L, 14, 100, 352)),
    ("大幅负值(-10)", torch.full((L, 14, 100, 352), -10.0)),
    ("接近阈值(-4.6,即sigmoid≈0.01)", torch.full((L, 14, 100, 352), -4.6)),
):
    sm = psm.sigmoid().max(dim=1, keepdim=True)[0]
    mask, rate = comm([psm], 1)
    frac = float((mask > 0).float().mean())
    res[name] = {"sigmoid_mean": float(sm.mean()), "sigmoid_min": float(sm.min()),
                 "mask_nonzero_frac": frac, "rate": float(rate.mean()) if hasattr(rate, "mean") else float(rate)}
    print(f"\n{name}: sigmoid 均值={sm.mean():.4f} 最小={sm.min():.4f}")
    print(f"  掩码非零比例={frac:.4f}   官方 communication_rate={float(rate.mean()) if hasattr(rate,'mean') else rate:.4f}")

print("\n=== 结论关键 ===")
print("threshold=0.01 对应 raw psm ≈ -4.6；只有当 psm < -4.6 时掩码才为 0。")
print("真实推理时 psm 是 cls_head 的输出（logits），需要实测其分布才知道阈值是否真的在筛。")

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

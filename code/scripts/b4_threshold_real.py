# -*- coding: utf-8 -*-
"""0.8.2 决定性检查：真实推理时，Where2comm 自带的置信度阈值掩码到底筛不筛？

背景：b4_residual_dep 里扰动未到源 psm 后，其掩码差恒为 0。怀疑 threshold=0.01 对真实 psm 从不生效。
另：合成 -10 输入时掩码非零比 0.2（=1/5）很反常，一并查清。

做法：真实推理 1 帧，抓 psm_single，直接调 Communication，统计：
   - psm 的 raw 分布（min/mean/max/p1/p50/p99）
   - sigmoid 后分布
   - 掩码非零比例、官方 communication_rate
   - 与 threshold 对应的 raw 临界值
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
from torch.utils.data import DataLoader, Subset  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
install()

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_threshold_real.json")
CAP = {}

_fuse = W.Where2comm.forward


def _cap(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if "psm" not in CAP and psm_single is not None:
        CAP["psm"] = psm_single.detach().cpu().clone()
        CAP["rl"] = record_len.detach().cpu().clone()
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _cap

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(Subset(ds, [0]), batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
for batch in dl:
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    break

psm = CAP["psm"]
rl = CAP["rl"]
print(f"psm 形状 {tuple(psm.shape)}  record_len={rl.tolist()}")

res = {"psm_shape": list(psm.shape), "record_len": rl.tolist()}
r = psm.float()
res["raw"] = {"min": float(r.min()), "max": float(r.max()), "mean": float(r.mean()),
              "p1": float(r.quantile(0.01)), "p50": float(r.quantile(0.5)),
              "p99": float(r.quantile(0.99))}
print(f"raw psm: min={res['raw']['min']:.3f} p1={res['raw']['p1']:.3f} "
      f"p50={res['raw']['p50']:.3f} p99={res['raw']['p99']:.3f} max={res['raw']['max']:.3f}")

sm = r.sigmoid().max(dim=1, keepdim=True)[0]
res["sigmoid"] = {"min": float(sm.min()), "p1": float(sm.quantile(0.01)),
                  "p50": float(sm.quantile(0.5)), "max": float(sm.max())}
print(f"sigmoid: min={res['sigmoid']['min']:.4f} p1={res['sigmoid']['p1']:.4f} "
      f"p50={res['sigmoid']['p50']:.4f} max={res['sigmoid']['max']:.4f}")

fuse_net = None
for _n, m in model.named_modules():
    if isinstance(m, W.Where2comm):
        fuse_net = m
        break
comm = fuse_net.naive_communication
thr = float(comm.threshold)
raw_crit = float(np.log(thr / (1 - thr)))
res["threshold"] = thr
res["raw_critical"] = raw_crit
print(f"\nthreshold={thr}  对应 raw 临界值 = ln(t/(1-t)) = {raw_crit:.3f}")

# 直接调 Communication
bcm = list(torch.split(psm, rl.tolist(), dim=0))
masks, rate = comm(bcm, 1)
frac = float((masks > 0).float().mean())
res["mask_nonzero_frac"] = frac
res["communication_rate"] = float(rate.mean()) if hasattr(rate, "mean") else float(rate)
print(f"掩码形状 {tuple(masks.shape)}  非零比例 = {frac:.4f}")
print(f"官方 communication_rate = {res['communication_rate']:.4f}")

# 逐源看
print("\n逐源掩码非零比例：")
per = []
for i in range(masks.shape[0]):
    f = float((masks[i] > 0).float().mean())
    per.append(round(f, 4))
    print(f"  源{i}: {f:.4f}")
res["per_source_nonzero"] = per

print("\n=== 判定 ===")
if frac > 0.999:
    print("  ★ 掩码几乎全为 1 —— 官方阈值在真实推理下**根本不筛**，communication_rate=1.0")
    print("  => 置信度掩码路径对『未到源』无残留影响，但也意味着 Where2comm 的裁剪在 eval 下是空操作")
else:
    print(f"  掩码确实在筛（非零比 {frac:.3f}），需按源检查未到源的影响")

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

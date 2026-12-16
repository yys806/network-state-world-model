# -*- coding: utf-8 -*-
"""0.8.3 三件收尾：
  1. 重算「排除两个背景通道 {0,7}」后的掩码筛选比例（纠正 0.8.2 算错的那条）
  2. 抽 4 帧确认「communication_rate=1.0」不是单帧巧合
  3. 解释合成输入 -10 时非零比 0.2 的来源（regroup 切分行为）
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
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_mask_followup.json")
CAP = {"frames": []}
_fuse = W.Where2comm.forward


def _cap(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if psm_single is not None and len(CAP["frames"]) < 4:
        CAP["frames"].append({"psm": psm_single.detach().cpu().clone(),
                              "rl": record_len.detach().cpu().clone()})
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _cap

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

# 抽 4 帧：0, 5, 20, 40（覆盖高源数与低源数）
picks = [0, 5, 20, 40]
dl = DataLoader(Subset(ds, picks), batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
for batch in dl:
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)

fuse_net = None
for _n, m in model.named_modules():
    if isinstance(m, W.Where2comm):
        fuse_net = m
        break
comm = fuse_net.naive_communication
thr = float(comm.threshold)

res = {"threshold": thr, "frames": []}
print(f"threshold={thr}\n")

for k, item in enumerate(CAP["frames"]):
    psm = item["psm"].float()
    rl = item["rl"]
    L = psm.shape[0]
    bcm = list(torch.split(psm, rl.tolist(), dim=0))
    masks, rate = comm(bcm, 1)

    sm_all = psm.sigmoid().max(dim=1, keepdim=True)[0]
    # 正确排除两个 anchor 的背景通道 0 和 7
    keep = [c for c in range(psm.shape[1]) if c not in (0, 7)]
    sm_fg = psm[:, keep].sigmoid().max(dim=1, keepdim=True)[0]

    row = {
        "frame_idx": picks[k], "L": L,
        "mask_nonzero_all": float((masks > 0).float().mean()),
        "official_rate": float(rate.mean()) if hasattr(rate, "mean") else float(rate),
        "sig_max_all_gt_thr": float((sm_all > thr).float().mean()),
        "sig_max_fg_gt_thr": float((sm_fg > thr).float().mean()),
        "fg_frac_mean": float(sm_fg.mean()),
        "fg_frac_min": float(sm_fg.min()),
    }
    res["frames"].append(row)
    print(f"帧{picks[k]:>2} L={L:>2}  掩码非零={row['mask_nonzero_all']:.4f}  "
          f"官方rate={row['official_rate']:.4f}")
    print(f"        含全通道>thr={row['sig_max_all_gt_thr']:.4f}  "
          f"仅前景(排除0,7)>thr={row['sig_max_fg_gt_thr']:.4f}  "
          f"前景均值={row['fg_frac_mean']:.4f} 最小={row['fg_frac_min']:.4f}")

# 解释合成输入 -10 的非零比 0.2
print("\n=== 合成输入 -10 时非零比 0.2 的来源 ===")
psm_t = torch.full((5, 14, 100, 352), -10.0)
bcm = list(torch.split(psm_t, [5], dim=0))
m_t, r_t = comm(bcm, 1)
print(f"  输入 L=5，record_len=[5] → regroup 得到 {len(bcm)} 组，第 0 组形状 {tuple(bcm[0].shape)}")
print(f"  掩码形状 {tuple(m_t.shape)}  非零比 {float((m_t>0).float().mean()):.4f}")
print("  说明：掩码对全零/全负输入本应全 0，但代码第 141 行 communication_mask[0]=1 强制 ego 为 1，")
print("       所以非零比 = 1/L = 1/5 = 0.2。这是 ego 强制置位，不是 bug。")
res["synth_minus10_nonzero"] = float((m_t > 0).float().mean())
res["synth_explanation"] = "非零比 1/L = 0.2 来自第 141 行 communication_mask[0]=1 的 ego 强制置位"

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

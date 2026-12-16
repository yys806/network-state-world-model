# -*- coding: utf-8 -*-
"""V1-V4 独立验证与核实脚本（1 帧，11 源）。
核实：
  V1: 通道语义复现（14 通道 sigmoid 均值）
  V2: 修复后每像素值域（前景 max 中位数 vs 全通道 max 中位数）
  V3: 块间可区分度（修复后块均值 std vs 修复前块均值 std）
  V4: conf (fg_max) 与 L2 的 Spearman 相关系数，以及 conf_fg_sum 与 L2 的相关系数
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import types
import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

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
import opencood.pcdet_utils.roiaware_pool3d as _rp
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml
from torch.utils.data import DataLoader, Subset
from opencood.data_utils.datasets import build_dataset
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W
from opencood.tools import train_utils, inference_utils
from b3_core import BLK, build_ledger
from b3_determinism_patch import install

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
CAP = {}
_fuse = W.Where2comm.forward
def _cap(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if "psm" not in CAP and psm_single is not None:
        CAP["psm"] = psm_single.detach().cpu().clone()
    if "x" not in CAP:
        CAP["x"] = x.detach().cpu().clone()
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

psm = CAP["psm"].float() # (11, 14, 100, 352)
x = CAP["x"]             # (11, 64, 200, 704)
N, C, h, w = psm.shape
H, Wd = x.shape[2], x.shape[3]

print("=== V1: 14 通道独立检验 ===")
per_ch = []
for c in range(C):
    sm = psm[:, c].sigmoid()
    m_val = float(sm.mean())
    gt_001 = float((sm > 0.01).float().mean())
    per_ch.append((c, float(psm[:, c].mean()), m_val, gt_001))
    print(f"ch{c:>2}: raw_mean={psm[:, c].mean():7.3f}, sigmoid_mean={m_val:7.4f}, frac>0.01={gt_001:7.4f}")

ch0_7_ok = (per_ch[0][2] > 0.9 and per_ch[7][2] > 0.9)
others_ok = all(per_ch[c][2] < 0.01 for c in range(C) if c not in (0, 7))
print(f"V1 判定: ch0 & ch7 > 0.9? {ch0_7_ok}; 其他通道 < 0.01? {others_ok}; V1 通过: {ch0_7_ok and others_ok}")

print("\n=== V2: 像素级值域检验 ===")
FG = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
sig = psm.sigmoid()
all_max = sig.max(dim=1, keepdim=True)[0]
fg_max = sig[:, FG, :, :].max(dim=1, keepdim=True)[0]
fg_sum = sig[:, FG, :, :].sum(dim=1, keepdim=True)

med_all = float(torch.median(all_max))
med_fg_max = float(torch.median(fg_max))
mean_all = float(torch.mean(all_max))
mean_fg_max = float(torch.mean(fg_max))
print(f"全通道 max: median = {med_all:.4f}, mean = {mean_all:.4f}")
print(f"前景通道 max: median = {med_fg_max:.4f}, mean = {mean_fg_max:.4f}")
print(f"V2 判定: 前景 max 中位数 < 0.05? {med_fg_max < 0.05} (实际={med_fg_max:.4f})")

print("\n=== 对齐到特征图尺寸 200x704 并建账本 ===")
A_all = F.interpolate(all_max, size=(H, Wd), mode="bilinear", align_corners=False)[:, 0].numpy()
A_fg = F.interpolate(fg_max, size=(H, Wd), mode="bilinear", align_corners=False)[:, 0].numpy()
A_fg_sum = F.interpolate(fg_sum, size=(H, Wd), mode="bilinear", align_corners=False)[:, 0].numpy()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
def meta_from_batch(batch, N):
    counts = {}
    for t in agent_order:
        rl = batch["ego"].get(t, {}).get("record_len", None)
        counts[t] = int(np.asarray(rl.detach().cpu().numpy()).ravel()[0]) if rl is not None else 0
    meta, s = [], 0
    for t in agent_order:
        for k in range(counts.get(t, 0)):
            if s >= N: break
            meta.append({"src_idx": s, "src_type": t, "is_ego": (t == ego_type and k == 0), "agent_id": f"{t}_{k}"})
            s += 1
    while len(meta) < N:
        meta.append({"src_idx": len(meta), "src_type": "unknown", "is_ego": False, "agent_id": f"u{len(meta)}"})
    return meta[:N]

meta = meta_from_batch(batch, N)
rows, full_bytes, n_nonempty = build_ledger(x, meta, "val|000", seed="20261121")

# 计算各块统计量
cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
X_np = x.numpy()
l2_list = []
conf_old_list = []
conf_fg_list = []
conf_sum_list = []

for r in cand:
    s, r0, c0, hh, ww = r["src_idx"], r["blk_r0"], r["blk_c0"], r["blk_hh"], r["blk_ww"]
    blk = X_np[s, :, r0:r0 + hh, c0:c0 + ww]
    l2 = float(np.linalg.norm(blk.astype(np.float64)))
    c_old = float(A_all[s, r0:r0 + hh, c0:c0 + ww].mean())
    c_fg = float(A_fg[s, r0:r0 + hh, c0:c0 + ww].mean())
    c_sum = float(A_fg_sum[s, r0:r0 + hh, c0:c0 + ww].mean())
    l2_list.append(l2)
    conf_old_list.append(c_old)
    conf_fg_list.append(c_fg)
    conf_sum_list.append(c_sum)

l2_arr = np.array(l2_list)
c_old_arr = np.array(conf_old_list)
c_fg_arr = np.array(conf_fg_list)
c_sum_arr = np.array(conf_sum_list)

print(f"\n非空非 ego 块数: {len(cand)}")
print("=== V3: 块间可区分度检验 ===")
std_old = float(np.std(c_old_arr))
std_fg = float(np.std(c_fg_arr))
std_sum = float(np.std(c_sum_arr))
print(f"旧 conf (全通道 max) 块均值: mean = {np.mean(c_old_arr):.6f}, std = {std_old:.6f}, min = {np.min(c_old_arr):.6f}, max = {np.max(c_old_arr):.6f}")
print(f"修 conf (前景 max)   块均值: mean = {np.mean(c_fg_arr):.6f}, std = {std_fg:.6f}, min = {np.min(c_fg_arr):.6f}, max = {np.max(c_fg_arr):.6f}")
print(f"修 conf (前景 sum)   块均值: mean = {np.mean(c_sum_arr):.6f}, std = {std_sum:.6f}, min = {np.min(c_sum_arr):.6f}, max = {np.max(c_sum_arr):.6f}")
print(f"std 相对变异系数 (std/mean): 旧={std_old/np.mean(c_old_arr):.6f}, 新={std_fg/np.mean(c_fg_arr):.6f} (变异系数增大 { (std_fg/np.mean(c_fg_arr))/(std_old/np.mean(c_old_arr)):.1f} 倍)")
print(f"V3 判定: 修复后块均值区分度显著增大? {std_fg/np.mean(c_fg_arr) > 10 * (std_old/np.mean(c_old_arr))}")

print("\n=== V4: 与 L2 的相关性检验 ===")
sp_old_l2, p_old = spearmanr(c_old_arr, l2_arr)
sp_fg_l2, p_fg = spearmanr(c_fg_arr, l2_arr)
sp_sum_l2, p_sum = spearmanr(c_sum_arr, l2_arr)
sp_fg_old, _ = spearmanr(c_fg_arr, c_old_arr)
sp_fg_sum, _ = spearmanr(c_fg_arr, c_sum_arr)

print(f"Spearman(旧 conf, L2): {sp_old_l2:.4f} (p={p_old:.2e})")
print(f"Spearman(新 conf_fg_max, L2): {sp_fg_l2:.4f} (p={p_fg:.2e})")
print(f"Spearman(新 conf_fg_sum, L2): {sp_sum_l2:.4f} (p={p_sum:.2e})")
print(f"Spearman(新 conf_fg_max, 旧 conf): {sp_fg_old:.4f}")
print(f"Spearman(新 conf_fg_max, 新 conf_fg_sum): {sp_fg_sum:.4f}")

out_data = {
    "V1_ok": bool(ch0_7_ok and others_ok),
    "per_channel": [{"ch": c[0], "raw": c[1], "sig": c[2], "frac": c[3]} for c in per_ch],
    "V2_med_fg": med_fg_max,
    "V2_med_all": med_all,
    "V3_std_old": std_old,
    "V3_std_fg": std_fg,
    "V4_spearman_old_l2": float(sp_old_l2),
    "V4_spearman_fg_l2": float(sp_fg_l2),
    "V4_spearman_sum_l2": float(sp_sum_l2),
    "V4_spearman_fg_sum": float(sp_fg_sum),
}
with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/verify_conf_v1_v4.json", "w") as f:
    json.dump(out_data, f, indent=2)
print("\n写入完成: /mnt/d/shen/PKU/PIJWM/code/artifacts/verify_conf_v1_v4.json")

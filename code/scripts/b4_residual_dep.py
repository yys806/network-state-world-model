# -*- coding: utf-8 -*-
"""0.8.2 残留依赖检查（GPT Q4 要求）。

问题：本轮只改了注意力掩码，置信度掩码 `x = x * communication_masks` 仍按全量 psm 生效。
     如果未到源的 psm 能影响有效源的特征，那「到达包集 -> AP」就不是只由到达集决定。

做法：固定到达集（src_valid），只扰动未到源的 psm，看：
   R1 有效源的 communication_masks 是否变化
   R2 最终 x_fuse 是否变化
   R3 若用 arrived 生成 src_valid，sent 与 arrived 全一致时（B3/B4 现状）结果应与 sent 版相同

判据（GPT 给的）：若有效源掩码或 x_fuse 变化，就不能把当前完整路径视为只由到达集合及其内容决定。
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
import torch.nn.functional as F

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
from opencood.models.where2comm_modules.where2comm_fuse import (  # noqa: E402
    ScaledDotProductAttention, AttentionFusion,
)

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_residual_dep.json")
CUR = {"valid": None, "masks": None}

_orig_sdpa = ScaledDotProductAttention.forward
_orig_af = AttentionFusion.forward


def _sdpa_masked(self, query, key, value, src_valid=None):
    score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim
    if src_valid is not None:
        v = torch.as_tensor(src_valid, dtype=torch.bool, device=score.device)
        score = score.masked_fill(~v[None, None, :], float("-inf"))
    return torch.bmm(F.softmax(score, -1), value)


def _af_masked(self, x, src_valid=None):
    cav_num, C, H, W = x.shape
    x = x.view(cav_num, C, -1).permute(2, 0, 1)
    ctx = self.att(x, x, x, src_valid=src_valid)
    return ctx.permute(1, 2, 0).view(cav_num, C, H, W)[0]


ScaledDotProductAttention.forward = _sdpa_masked
AttentionFusion.forward = _af_masked

_orig_w2c = W.Where2comm.forward


def _w2c_masked(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["valid"] is None:
        return _orig_w2c(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    _, C, H, W = x.shape
    B = pairwise_t_matrix.shape[0]
    ups = []
    communication_rates = None
    for i in range(self.num_levels):
        x = backbone.blocks[i](x)
        if i == 0 and not self.fully:
            bcm = self.regroup(psm_single, record_len)
            communication_masks, communication_rates = self.naive_communication(bcm, B)
            if x.shape[-1] != communication_masks.shape[-1]:
                communication_masks = F.interpolate(
                    communication_masks, size=(x.shape[-2], x.shape[-1]),
                    mode="bilinear", align_corners=False)
            CUR["masks"] = communication_masks.detach().clone()   # 抓下来做比较
            x = x * communication_masks
        bnf = self.regroup(x, record_len)
        fused = []
        for b in range(B):
            nf = bnf[b]
            sv = CUR["valid"]
            if sv is not None and len(sv) != nf.shape[0]:
                raise RuntimeError(f"src_valid {len(sv)} != 源数 {nf.shape[0]}")
            fused.append(self.fuse_modules[i](nf, src_valid=sv))
        x_fuse = torch.stack(fused)
        ups.append(backbone.deblocks[i](x_fuse) if len(backbone.deblocks) > 0 else x_fuse)
    x_fuse = torch.cat(ups, dim=1) if len(ups) > 1 else ups[0]
    if len(backbone.deblocks) > self.num_levels:
        x_fuse = backbone.deblocks[-1](x_fuse)
    return x_fuse, communication_rates


W.Where2comm.forward = _w2c_masked

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

fuse_net = None
for _n, m in model.named_modules():
    if isinstance(m, W.Where2comm):
        fuse_net = m
        break
bb = None
for _n, m in model.named_modules():
    if hasattr(m, "blocks") and hasattr(m, "deblocks"):
        bb = m
        break
assert fuse_net is not None and bb is not None

torch.manual_seed(0)
L, C, Hf, Wf = 5, 64, 200, 704
x = torch.randn(L, C, Hf, Wf) * 0.5
psm = torch.randn(L, 14, 100, 352)
tm = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(1, L, L, 1, 1)
rl = torch.tensor([L])
valid = [True, True, False, False, False]      # ego + 1 个有效远端

res = {"L": L, "valid": valid}

def run(psm_in):
    CUR["valid"] = valid
    CUR["masks"] = None
    with torch.no_grad():
        o, _ = _w2c_masked(fuse_net, x, psm_in, rl, tm, bb)
    return o, CUR["masks"]


print("=== 基准（原始 psm）===")
o0, m0 = run(psm)
print(f"  masks 形状 {tuple(m0.shape)}  x_fuse 形状 {tuple(o0.shape)}")

# ---------- R1/R2：只扰动未到源的 psm ----------
print("\n=== R1/R2：只扰动未到源（下标 2,3,4）的 psm，有效源 psm 不变 ===")
psm_pert = psm.clone()
psm_pert[2:] = torch.randn_like(psm_pert[2:]) * 3.0     # 大幅扰动
o1, m1 = run(psm_pert)

# 有效源掩码（下标 0,1）是否有变化
d_mask_valid = float((m0[0:2] - m1[0:2]).abs().max())
d_mask_invalid = float((m0[2:] - m1[2:]).abs().max())
d_out = float((o0 - o1).abs().max())
res["R1_valid_mask_max_abs_diff"] = d_mask_valid
res["R1_invalid_mask_max_abs_diff"] = d_mask_invalid
res["R2_xfuse_max_abs_diff"] = d_out
print(f"  有效源掩码差 = {d_mask_valid:.3e}")
print(f"  未到源掩码差 = {d_mask_invalid:.3e}（应很大，说明扰动确实生效）")
print(f"  x_fuse 差 = {d_out:.3e}")
print(f"  -> R1 {'PASS 有效源掩码不受影响' if d_mask_valid == 0.0 else 'FAIL 有效源掩码被污染'}")
print(f"  -> R2 {'PASS x_fuse 不受影响' if d_out == 0.0 else 'FAIL x_fuse 被污染'}")

# ---------- 极端扰动：未到源 psm 置全零 / 全一 ----------
print("\n=== R1b/R2b：未到源 psm 极端取值 ===")
for name, val in (("全零", 0.0), ("全大", 20.0)):
    psm_e = psm.clone()
    psm_e[2:] = val
    o2, m2 = run(psm_e)
    dv = float((m0[0:2] - m2[0:2]).abs().max())
    do = float((o0 - o2).abs().max())
    res[f"R1b_{name}_valid_mask_diff"] = dv
    res[f"R2b_{name}_xfuse_diff"] = do
    print(f"  {name}: 有效源掩码差={dv:.3e}  x_fuse差={do:.3e}  "
          f"{'PASS' if (dv == 0.0 and do == 0.0) else 'FAIL'}")

# ---------- R3：sent vs arrived ----------
print("\n=== R3：src_valid 用 sent 还是 arrived（B3/B4 现状：两者全一致）===")
res["R3_note"] = ("B3/B4 的账本里 sent 与 arrived 恒相等（装得下就立即到达，无丢包模型），"
                  "因此本轮 sent/arrived 选择不影响结果；转丙引入丢包与截止期后必须改用 arrived。")

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print("\n=== 汇总 ===")
print(f"  R1 有效源掩码不受未到源 psm 影响: {'PASS' if res['R1_valid_mask_max_abs_diff'] == 0.0 else 'FAIL'}")
print(f"  R2 x_fuse 不受未到源 psm 影响:    {'PASS' if res['R2_xfuse_max_abs_diff'] == 0.0 else 'FAIL'}")

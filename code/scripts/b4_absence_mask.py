# -*- coding: utf-8 -*-
"""0.8.1 未收到语义修正：把「未到源」在注意力里掩成「不存在」。

按 GPT 裁决（notes/dialogues/PIJWM-0.8.1-未收到语义修正/gpt_approve.md）：
  - 掩码只加 key 列（softmax 最后一维），不加 query 行（整行 -inf 会让 softmax 出 NaN）
  - 不动 x * communication_masks（置信度路径本轮不改，另做残留检查）
  - 不传 src_valid 时走原路径，逐位不变
  - src_valid 用 arrived，不用 sent

三个测试：
  T1 入口对照：同一份注意力入口张量，比较「多源+仅 ego 有效」与「仅 ego+无掩码」 -> 隔离验注意力
  T2 完整路径 N1：多源+仅 ego 有效 vs 仅 ego 喂入 -> x_fuse 最大绝对差
  T3 辨别力对照：ego + 1 有效远端 + 1 无效远端，掩码版 vs 物理只保留有效源
  T4 N2 回归：src_valid=None 与改动前逐位相同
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
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_absence_mask.json")
CUR = {"valid": None}

# ---------- 1. 替换 ScaledDotProductAttention.forward，支持 key 侧掩码 ----------
_orig_sdpa = ScaledDotProductAttention.forward


def _sdpa_masked(self, query, key, value, src_valid=None):
    score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim
    if src_valid is not None:
        # src_valid: (L,) bool，key 侧；只加在最后一维（key 维）
        v = torch.as_tensor(src_valid, dtype=torch.bool, device=score.device)
        score = score.masked_fill(~v[None, None, :], float("-inf"))
    attn = F.softmax(score, -1)
    return torch.bmm(attn, value)


ScaledDotProductAttention.forward = _sdpa_masked

# ---------- 2. 替换 AttentionFusion.forward，透传掩码 ----------
_orig_af = AttentionFusion.forward


def _af_masked(self, x, src_valid=None):
    cav_num, C, H, W = x.shape
    x = x.view(cav_num, C, -1).permute(2, 0, 1)      # (H*W, cav_num, C)
    ctx = self.att(x, x, x, src_valid=src_valid)
    ctx = ctx.permute(1, 2, 0).view(cav_num, C, H, W)[0]
    return ctx


AttentionFusion.forward = _af_masked

# ---------- 3. 替换 Where2comm.forward，把 src_valid 从调用侧传下去 ----------
_orig_w2c = W.Where2comm.forward


def _w2c_masked(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    """只在多尺度分支里把 CUR['valid'] 传给 fuse_modules；其余逻辑照原样。"""
    if CUR["valid"] is None:
        return _orig_w2c(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    _, C, H, W = x.shape
    B = pairwise_t_matrix.shape[0]
    if not self.multi_scale:
        raise RuntimeError("本补丁只覆盖 multi_scale 分支")

    ups = []
    for i in range(self.num_levels):
        x = backbone.blocks[i](x)
        if i == 0:
            if not self.fully:
                batch_confidence_maps = self.regroup(psm_single, record_len)
                communication_masks, communication_rates = self.naive_communication(
                    batch_confidence_maps, B)
                if x.shape[-1] != communication_masks.shape[-1]:
                    communication_masks = F.interpolate(
                        communication_masks, size=(x.shape[-2], x.shape[-1]),
                        mode="bilinear", align_corners=False)
                x = x * communication_masks
        batch_node_features = self.regroup(x, record_len)
        x_fuse = []
        for b in range(B):
            nf = batch_node_features[b]
            sv = CUR["valid"]
            if sv is not None and len(sv) != nf.shape[0]:
                raise RuntimeError(f"src_valid 长度 {len(sv)} != 源数 {nf.shape[0]}")
            x_fuse.append(self.fuse_modules[i](nf, src_valid=sv))
        x_fuse = torch.stack(x_fuse)
        ups.append(backbone.deblocks[i](x_fuse) if len(backbone.deblocks) > 0 else x_fuse)
    x_fuse = torch.cat(ups, dim=1) if len(ups) > 1 else ups[0]
    if len(backbone.deblocks) > self.num_levels:
        x_fuse = backbone.deblocks[-1](x_fuse)
    return x_fuse, communication_rates


W.Where2comm.forward = _w2c_masked

# ---------- 载模型 ----------
with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

fuse_net = None
for name, m in model.named_modules():
    if isinstance(m, W.Where2comm):
        fuse_net = m
        break
assert fuse_net is not None, "找不到 Where2comm 模块"

res = {}
torch.manual_seed(0)
L, C, H, Wd = 4, 64, 200, 704
x_all = torch.randn(L, C, H, Wd) * 0.5

# ============ T1 入口对照：同一份入口张量，只测注意力 ============
print("=== T1 入口对照（隔离验注意力）===")
af = fuse_net.fuse_modules[0]
xin = torch.randn(L, C, 25, 88) * 0.5          # 用小尺寸加速
out_multi_onlyego = af(xin, src_valid=[True] + [False] * (L - 1))
out_ego_only = af(xin[0:1], src_valid=None)
d1 = float((out_multi_onlyego - out_ego_only).abs().max())
res["T1_entry_max_abs_diff"] = d1
print(f"  max|多源仅ego有效 − 仅ego| = {d1:.3e}   {'PASS' if d1 <= 1e-5 else 'FAIL'}")

# ============ T4 N2 回归：src_valid=None 逐位不变 ============
print("\n=== T4 N2 回归（src_valid=None 与改动前逐位相同）===")
with torch.no_grad():
    out_none = af(xin, src_valid=None)
    # 用模块级替换临时还原原版，不碰实例属性
    AttentionFusion.forward = _orig_af
    ScaledDotProductAttention.forward = _orig_sdpa
    out_orig = af(xin)
    AttentionFusion.forward = _af_masked
    ScaledDotProductAttention.forward = _sdpa_masked
d4 = float((out_none - out_orig).abs().max())
res["T4_none_vs_orig_max_abs_diff"] = d4
print(f"  max|None版 − 原版| = {d4:.3e}   {'PASS' if d4 == 0.0 else 'FAIL'}")

# ============ T3 辨别力对照：ego + 1 有效远端 + 1 无效远端 ============
print("\n=== T3 辨别力对照（有无效远端在场时，掩码版 vs 物理只留有效源）===")
xin3 = torch.randn(3, C, 25, 88) * 0.5          # [ego, 有效远端, 无效远端]
with torch.no_grad():
    masked3 = af(xin3, src_valid=[True, True, False])
    physical2 = af(xin3[:2], src_valid=None)        # 物理上只喂前两个
d3 = float((masked3 - physical2).abs().max())
res["T3_with_one_valid_max_abs_diff"] = d3
print(f"  max|掩码版 − 物理只留有效源| = {d3:.3e}   {'PASS' if d3 <= 1e-5 else 'FAIL'}")

# 反例：若误把全部远端都掩掉，会与 physical2 明显不同
with torch.no_grad():
    wrong = af(xin3, src_valid=[True, False, False])
d3w = float((wrong - physical2).abs().max())
res["T3_negative_control_max_abs_diff"] = d3w
print(f"  （反例：误删全部远端）max差 = {d3w:.3e}   应远大于 1e-5")

# ============ T2 完整路径 N1 ============
print("\n=== T2 完整路径（多源仅ego有效 vs 仅ego喂入）===")
psm = torch.randn(L, 14, 100, 352)
rl_multi = torch.tensor([L])
rl_one = torch.tensor([1])
tm = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(1, L, L, 1, 1)
bb = None
for name, m in model.named_modules():
    if hasattr(m, "blocks") and hasattr(m, "deblocks"):
        bb = m
        break

with torch.no_grad():
    CUR["valid"] = [True] + [False] * (L - 1)
    o_multi, _ = _w2c_masked(fuse_net, x_all, psm, rl_multi, tm, bb)
    CUR["valid"] = None
    o_one, _ = _w2c_masked(fuse_net, x_all[0:1], psm[0:1], rl_one, tm[:, :1, :1], bb)
d2 = float((o_multi - o_one).abs().max())
res["T2_fullpath_max_abs_diff"] = d2
print(f"  max|x_fuse 多源仅ego有效 − 仅ego| = {d2:.3e}   {'PASS' if d2 <= 1e-5 else 'FAIL'}")
print(f"  形状 多源={tuple(o_multi.shape)}  仅ego={tuple(o_one.shape)}")

res["note"] = ("按 GPT 裁决，本轮只能主张「在保留源进入注意力的特征相同的前提下，"
               "屏蔽未到源与在注意力入口删除该源等价」；不能主张完整路径已满足未到源不存在。")
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

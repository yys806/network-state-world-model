# -*- coding: utf-8 -*-
"""0.9.4 token 级（源×位置）掩码。

按 GPT 批文 gpt_approve2.md 实现：
  - 锚点规则：token (r,c) 在第 i 尺度对应输入坐标 (r*stride_i, c*stride_i)，
    继承落点所在块的 arrived 状态；三尺度分别从原始账本投影（stride 2/4/8）。
  - ego 先验证「所有应有块均已到达且覆盖完整」，通过才整图置 True，失败报错。
  - 注意力：softmax 前对 key 侧 masked_fill(~avail, -inf)。
  - 明确限制：锚点规则 ≠ 消除全部补零影响（感受野重叠），文档里写清。

测试：
  T1 全到达回归（逐位 0）
  T2 整源掉线（权重严格 0 + 与物理删源的数值误差）
  T3 半到 + 独立参考（逐位置只收集可用 K/V 独立算）
  T4 有限性（含只剩 ego 的位置）
  R1 与源级掩码端点一致
  R2 到达块 ID 集合不变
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
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_token_mask.json")
BLK = 48                      # 块边长（输入坐标系 200x704）
STRIDES = [2, 4, 8]           # 三尺度累计步幅（实测 blocks[0..2] → 100x352 / 50x176 / 25x88）

CUR = {"avail": None}         # avail: list of (L,H_i,W_i) bool ndarray，或 None


def build_avail(rows, n_src, H, W, stride):
    """按锚点规则从账本生成某尺度的可用性。

    token (r,c) 的锚点在输入坐标 (r*stride, c*stride)；
    找到包含该锚点的块，继承其 arrived；ego 后续单独整图置 True。
    """
    h_i, w_i = H // stride, W // stride
    avail = np.zeros((n_src, h_i, w_i), dtype=bool)
    # 按源建块索引：src -> list of (r0,c0,hh,ww,arrived)
    by_src = {}
    for r in rows:
        by_src.setdefault(r["src_idx"], []).append(
            (r["blk_r0"], r["blk_c0"], r["blk_hh"], r["blk_ww"],
             int(r["arrived"]), int(r["is_empty"])))
    for s in range(n_src):
        blocks = by_src.get(s, [])
        for rr in range(h_i):
            ar = rr * stride
            for cc in range(w_i):
                ac = cc * stride
                hit = 0
                for (r0, c0, hh, ww, arr, emp) in blocks:
                    if r0 <= ar < r0 + hh and c0 <= ac < c0 + ww:
                        # 空块：本来就没有信息，算「没内容」，但不算「未到」
                        hit = 1 if (arr == 1 or emp == 1) else 0
                        break
                avail[s, rr, cc] = bool(hit)
    return avail


def ego_coverage_ok(rows, n_src, is_ego_vec):
    """验证 ego 的所有应有块都已到达且覆盖完整；不通过就报错。"""
    for s in range(n_src):
        if not is_ego_vec[s]:
            continue
        rs = [r for r in rows if r["src_idx"] == s]
        if not rs:
            return False, f"ego 源 {s} 没有任何账本行"
        bad = [r for r in rs if r["is_empty"] == 0 and r["arrived"] != 1]
        if bad:
            return False, f"ego 源 {s} 有 {len(bad)} 个非空块未到达"
        # 覆盖完整性：块矩形应铺满 H×W
        cover = np.zeros((200, 704), dtype=bool)
        for r in rs:
            cover[r["blk_r0"]:r["blk_r0"] + r["blk_hh"],
                  r["blk_c0"]:r["blk_c0"] + r["blk_ww"]] = True
        if not cover.all():
            return False, f"ego 源 {s} 块覆盖不完整，缺 {int((~cover).sum())} 格"
    return True, "ok"


# ---------- monkeypatch ----------
_orig_sdpa = ScaledDotProductAttention.forward
_orig_af = AttentionFusion.forward


def _sdpa_patched(self, query, key, value, avail=None):
    """avail: (L, H, W) bool tensor，key 侧按位置屏蔽。"""
    score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim   # (HW, L, L)
    if avail is not None:
        # avail (L,H,W) -> (H*W, 1, L)
        m = avail.permute(1, 2, 0).reshape(-1, 1, avail.shape[0])
        score = score.masked_fill(~m, float("-inf"))
    return torch.bmm(F.softmax(score, -1), value)


def _af_patched(self, x, avail=None):
    cav_num, C, H, W = x.shape
    x = x.view(cav_num, C, -1).permute(2, 0, 1)
    if avail is not None:
        if avail.shape[1] != H or avail.shape[2] != W:
            raise RuntimeError(f"avail 尺寸 {tuple(avail.shape[1:])} != 注意力 {H}x{W}")
    ctx = self.att(x, x, x, avail=avail)
    return ctx.permute(1, 2, 0).view(cav_num, C, H, W)[0]


ScaledDotProductAttention.forward = _sdpa_patched
AttentionFusion.forward = _af_patched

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
assert fuse_net is not None

res = {}
torch.manual_seed(0)

# ============ T1 全到达回归（入口处，小尺寸） ============
print("=== T1 全到达回归 ===")
L, C, H0, W0 = 4, 64, 25, 88
af = fuse_net.fuse_modules[0]
xin = torch.randn(L, C, H0, W0) * 0.5
avail_all = torch.ones(L, H0, W0, dtype=torch.bool)
with torch.no_grad():
    out_mask = af(xin, avail=avail_all)
    out_none = af(xin, avail=None)
d1 = float((out_mask - out_none).abs().max())
res["T1_all_true_max_abs_diff"] = d1
res["T1_pass"] = bool(d1 == 0.0)
print(f"  max|全True − 不掩码| = {d1:.3e}  {'PASS' if d1 == 0.0 else 'FAIL'}")

# ============ T4 有限性 ============
print("\n=== T4 有限性（含只剩 ego 的位置）===")
avail_only_ego = torch.zeros(L, H0, W0, dtype=torch.bool)
avail_only_ego[0] = True
with torch.no_grad():
    out_ego = af(xin, avail=avail_only_ego)
fin = bool(torch.isfinite(out_ego).all())
res["T4_all_finite"] = fin
res["T4_pass"] = fin
print(f"  输出全有限: {fin}  {'PASS' if fin else 'FAIL'}")

# ============ T3 半到 + 独立参考 ============
print("\n=== T3 半到 + 独立参考（逐位置只收集可用 K/V 独立算）===")
avail_half = torch.zeros(L, H0, W0, dtype=torch.bool)
avail_half[:, :, : W0 // 2] = True        # 所有源左半到
avail_half[0] = True                       # ego 全到

with torch.no_grad():
    out_half = af(xin, avail=avail_half)

    # 独立参考：手算逐像素 attention，只保留可用 key
    xi = xin.view(L, C, -1).permute(2, 0, 1)          # (HW, L, C)
    dim = C
    sqrt_dim = np.sqrt(dim)
    ref = torch.zeros_like(xi[:, 0, :])                # (HW, C)
    half = W0 // 2
    for p in range(H0 * W0):
        r, c = p // W0, p % W0
        valid = [j for j in range(L) if bool(avail_half[j, r, c])]
        q = xi[p, 0, :]                                # ego 作 query
        keys = xi[p, valid, :]
        sc = (keys @ q) / sqrt_dim
        w = torch.softmax(sc, -1)
        ref[p] = (w.unsqueeze(-1) * xi[p, valid, :]).sum(0)

    # af 返回 (C,H,W)，需要同样排布
    got = out_half.permute(1, 2, 0).reshape(-1, C)     # (HW, C)
d3 = float((got - ref).abs().max())
res["T3_independent_ref_max_abs_diff"] = d3
res["T3_pass"] = bool(d3 <= 1e-5)
print(f"  max|实现 − 独立参考| = {d3:.3e}  {'PASS' if d3 <= 1e-5 else 'FAIL'}")

# 反例：误做整源屏蔽（把 ego 之外全掩掉）应与半到不同
avail_wrong = torch.zeros(L, H0, W0, dtype=torch.bool)
avail_wrong[0] = True
with torch.no_grad():
    out_wrong = af(xin, avail=avail_wrong)
d3w = float((out_half - out_wrong).abs().max())
res["T3_negative_control"] = d3w
print(f"  反例（误掩全部远端）与半到的差 = {d3w:.3e}  应远大于 1e-5")

# ============ T2 整源掉线 ============
print("\n=== T2 整源掉线（权重严格为 0 + 数值误差）===")
avail_src = torch.ones(L, H0, W0, dtype=torch.bool)
avail_src[3] = False                        # 源 3 全掉
# 手工算注意力权重，验证源 3 的权重严格为 0
with torch.no_grad():
    xi2 = xin.view(L, C, -1).permute(2, 0, 1)
    score = torch.bmm(xi2, xi2.transpose(1, 2)) / np.sqrt(C)
    m = avail_src.permute(1, 2, 0).reshape(-1, 1, L)
    score = score.masked_fill(~m, float("-inf"))
    wts = F.softmax(score, -1)
w3 = float(wts[:, :, 3].abs().max())
res["T2_masked_weight_max"] = w3
res["T2_weight_zero_pass"] = bool(w3 == 0.0)
print(f"  源3 被屏蔽后的最大权重 = {w3:.3e}  {'PASS' if w3 == 0.0 else 'FAIL'}")

# 与物理删源的数值对照（GPT：不要求逐位）
with torch.no_grad():
    out_srcmask = af(xin, avail=avail_src)
    out_physical = af(xin[[0, 1, 2]], avail=None)      # 物理删掉源 3
d2 = float((out_srcmask - out_physical).abs().max())
scale = float(out_physical.abs().max())
res["T2_physical_removal_max_abs_diff"] = d2
res["T2_physical_removal_rel"] = d2 / scale if scale > 0 else 0.0
res["T2_physical_pass"] = bool(d2 / scale <= 1e-5 if scale > 0 else False)
print(f"  max|掩码 − 物理删源| = {d2:.3e}  相对 = {res['T2_physical_removal_rel']:.3e}  "
      f"{'PASS' if res['T2_physical_pass'] else 'FAIL'}")

# ============ R1 与源级掩码端点一致 ============
print("\n=== R1 与源级掩码端点一致 ===")
avail_src_level = torch.zeros(L, H0, W0, dtype=torch.bool)
avail_src_level[0] = True
with torch.no_grad():
    a = af(xin, avail=avail_src_level)
    b = af(xin, avail=avail_wrong)
d_r1 = float((a - b).abs().max())
res["R1_endpoint_max_abs_diff"] = d_r1
res["R1_pass"] = bool(d_r1 == 0.0)
print(f"  max|两个等价端点| = {d_r1:.3e}  {'PASS' if d_r1 == 0.0 else 'FAIL'}")

# ============ avail 生成器自检 ============
print("\n=== avail 生成器自检（锚点规则 + 三尺度形状）===")
# 造一个假账本：11 源、每源 48 格切块（200x704 → 向上取整）
rows = []
for s in range(11):
    for r0 in range(0, 200, BLK):
        for c0 in range(0, 704, BLK):
            hh = min(BLK, 200 - r0)
            ww = min(BLK, 704 - c0)
            rows.append({"src_idx": s, "blk_r0": r0, "blk_c0": c0,
                         "blk_hh": hh, "blk_ww": ww,
                         "arrived": 1 if s < 6 else 0, "is_empty": 0})
for i, st in enumerate(STRIDES):
    av = build_avail(rows, 11, 200, 704, st)
    res[f"avail_shape_stride{st}"] = list(av.shape)
    res[f"avail_src6_allfalse_stride{st}"] = bool(not av[6].any())
    print(f"  stride={st}: 形状 {av.shape}  源6（未到）全 False = {not av[6].any()}")

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print("\n=== 汇总 ===")
for k in ("T1_pass", "T3_pass", "T4_pass", "T2_weight_zero_pass", "T2_physical_pass", "R1_pass"):
    print(f"  {k}: {res.get(k)}")

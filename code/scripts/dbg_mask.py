# -*- coding: utf-8 -*-
"""调试：掩码到底有没有生效？打印注意力权重。"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
from opencood.models.where2comm_modules.where2comm_fuse import (  # noqa: E402
    ScaledDotProductAttention, AttentionFusion,
)

print("原始 ScaledDotProductAttention.forward 源码位置:")
import inspect  # noqa: E402
print(inspect.getsourcefile(ScaledDotProductAttention.forward))
print(inspect.getsource(ScaledDotProductAttention.forward))

# 手工复现：4 源，只有 ego 有效
torch.manual_seed(0)
L, C, H, W = 4, 64, 5, 7
x = torch.randn(L, C, H, W) * 0.5

af = AttentionFusion(C)
af.eval()

# 原版输出
with torch.no_grad():
    out_orig_multi = af(x)
    out_orig_ego = af(x[0:1])
print(f"\n原版：多源输出[0] 与 仅ego输出 的差 = {(out_orig_multi - out_orig_ego[0]).abs().max():.3e}")
print("  -> 原版本来就不相等（因为 softmax 把 ego 权重稀释了），这是问题本身")

# 手工算 attention，看权重
xi = x.view(L, C, -1).permute(2, 0, 1)   # (H*W, L, C)
att = af.att
score = torch.bmm(xi, xi.transpose(1, 2)) / att.sqrt_dim
w = F.softmax(score, -1)
print(f"\nscore 形状 {tuple(score.shape)}  权重形状 {tuple(w.shape)}")
print(f"像素0的权重矩阵（行=query源，列=key源）:\n{w[0]}")
print(f"像素0 ego 行的权重和 = {w[0,0].sum():.4f}  ego 自身权重 = {w[0,0,0]:.4f}")
print("  -> 只有 1/L 左右，其余被别的源分掉")

# 掩码后
v = torch.tensor([True, False, False, False])
sm = score.masked_fill(~v[None, None, :], float("-inf"))
wm = F.softmax(sm, -1)
print(f"\n掩码后像素0权重矩阵:\n{wm[0]}")
print(f"  是否有 NaN: {torch.isnan(wm).any().item()}")
ctx_m = torch.bmm(wm, xi)
ctx_o = torch.bmm(F.softmax(torch.bmm(xi[0:1], xi[0:1].transpose(1, 2)) / att.sqrt_dim, -1), xi[0:1])
print(f"\n掩码多源 ctx[0] 与 仅ego ctx 的差 = {(ctx_m[0] - ctx_o[0]).abs().max():.3e}")
print("  -> 若为 0，说明掩码数学上正确")

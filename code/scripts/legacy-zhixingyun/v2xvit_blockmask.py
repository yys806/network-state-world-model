#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2XViT 块级掩码注入（PIJWM 2.0）。

为什么这么做：选包发生在**发送端把特征传出去之前**，物理上发送端拿不到融合后的信息。
所以注入点必须在 `PointPillarTransformer.forward` 拼好 (B,L,H,W,C) 之后、进融合层之前。

为什么不把特征置零：置零后注意力仍会对这些位置算 softmax，分母包含它们，等于「收到了
一堆零」而不是「没收到」。必须把块掩码 AND 进融合层自己的 `com_mask`，那才是真正的缺失。

接口：
    install()                 打补丁（幂等）
    set_blocks(keep)          keep: (B,L,H,W) bool，True = 该块被发送
    clear_blocks()            恢复全传（等价于原模型）
    last_feat()               取最近一次 forward 到的 BEV 特征 (B,L,H,W,C+3)，用于算块字节
    block_bytes(...)          按 INT8+zlib+索引头估计每块字节数

安全性：clear_blocks() 之后行为必须与原模型逐位一致——这是「复现 37.86」那道门的前提。
"""
import zlib

import torch

_STATE = {"keep": None, "feat": None, "patched": False, "calls": 0}


def _shape_hint():
    return _STATE["feat"].shape if _STATE["feat"] is not None else None


def install():
    """幂等打补丁：包住 V2XTEncoder.forward，把块掩码按位与进 com_mask。"""
    if _STATE["patched"]:
        return
    from opencood.models.v2xvit_modules import v2xvit_basic as VB

    def encoder_forward(self, x, mask, spatial_correction_matrix):
        # x: (B, L, H, W, C)；记下来供算字节
        _STATE["feat"] = x.detach()
        # 原逻辑（与官方实现逐行一致），唯一改动是 com_mask 之后 AND 块掩码
        prior_encoding = x[..., -3:]
        feat = x[..., :-3]
        if self.use_RTE:
            dt = prior_encoding[:, :, 0, 0, 1].to(torch.int)
            feat = self.rte(feat, dt)
        feat = self.sttf(feat, mask, spatial_correction_matrix)
        if not self.use_roi_mask:
            com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        else:
            from opencood.models.sub_modules.torch_transformation_utils import (
                get_roi_and_cav_mask,
            )
            com_mask = get_roi_and_cav_mask(
                feat.shape, mask, spatial_correction_matrix,
                self.discrete_ratio, self.downsample_rate)
        _STATE["com_mask_shape"] = tuple(com_mask.shape)
        _STATE["com_mask_dtype"] = str(com_mask.dtype)
        keep = _STATE["keep"]
        if keep is not None:
            # 实测 com_mask 形状是 (B, H, W, 1, L)（最后一维是智能体数，不是 1）
            # keep 是 (B, L, H, W) → (B, H, W, 1, L)
            k = keep.permute(0, 2, 3, 1).unsqueeze(3).to(
                device=com_mask.device, dtype=com_mask.dtype)
            if tuple(k.shape) != tuple(com_mask.shape):
                raise RuntimeError(
                    f"块掩码形状 {tuple(k.shape)} 与 com_mask {tuple(com_mask.shape)} 不符")
            com_mask = com_mask * k
        for attn, ff in self.layers:
            feat = attn(feat, mask=com_mask, prior_encoding=prior_encoding)
            feat = ff(feat) + feat
        _STATE["calls"] += 1
        return feat

    VB.V2XTEncoder.forward = encoder_forward
    _STATE["patched"] = True
    print("[v2xvit_blockmask] patched V2XTEncoder.forward", flush=True)


def set_blocks(keep):
    """keep: (B,L,H,W) bool/uint8，True 表示该块被发送出去。"""
    _STATE["keep"] = keep


def clear_blocks():
    _STATE["keep"] = None


def last_feat():
    return _STATE["feat"]


def q_int8(t):
    """对称 INT8 量化，与 1.0.x 口径一致。"""
    scale = t.abs().amax().clamp(min=1e-8) / 127.0
    return (t / scale).round().clamp(-127, 127).to(torch.int8)


def block_bytes(t):
    """单块自包含包字节 = INT8 特征 + zlib + 4 字节块索引头。"""
    q = q_int8(t.contiguous()).cpu().numpy().tobytes()
    return len(zlib.compress(q, 6)) + 4


def make_grid_mask(B, L, H, W, block_h, block_w, keep_block_ids):
    """按块编号生成 (B,L,H,W) 布尔掩码。keep_block_ids: set of (bh,bw)。"""
    nb_h = (H + block_h - 1) // block_h
    nb_w = (W + block_w - 1) // block_w
    m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool)
    for bh, bw in keep_block_ids:
        if bh < nb_h and bw < nb_w:
            m[:, :, bh, bw] = True
    return m.repeat_interleave(block_h, dim=2).repeat_interleave(block_w, dim=3)[:, :, :H, :W]

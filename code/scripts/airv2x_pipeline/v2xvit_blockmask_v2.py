#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2XViT 块级掩码 + 截断/量化重建注入（PIJWM 2.1.33）

在 `v2xvit_blockmask.py` 基础上加一个「传过去的块也会被截断 + INT8 量化」的模拟。
原模块只做「哪些块传了」的掩码；但真实链路上，传过去的块也是被压过、量化过的，
接收端重建出来的特征与发送端原始特征不同。不模拟这一步，测出来的 AP 是虚假的乐观值。

新增接口：
    set_quant(tau=0.0, bits=8, cells=24)
        tau   : 相对块内 max 的截断阈值，|x| < tau*max 置零
        bits  : 量化位宽（8 = INT8）
        cells : 块边长（格数），必须与掩码用的块大小一致
    clear_quant()

语义：
    被 keep 的块 → 截断 + 量化重建后参与融合（模拟接收端）
    未 keep 的块 → 由 com_mask 置 0（模拟没收到）
"""
import zlib

import torch
import torch.nn.functional as F

_STATE = {"keep": None, "feat": None, "patched": False, "calls": 0,
          "quant": None, "recon": None}

_BLOCK_CACHE = {}


def install():
    """幂等打补丁：包住 V2XTEncoder.forward。"""
    if _STATE["patched"]:
        return
    from opencood.models.v2xvit_modules import v2xvit_basic as VB

    def encoder_forward(self, x, mask, spatial_correction_matrix):
        _STATE["feat"] = x.detach()

        # ---- 截断 + 量化重建（模拟接收端拿到的特征）----
        q = _STATE["quant"]
        if q is not None:
            tau, bits, cells = q
            prior = x[..., -3:]
            feat_q = _quantize_blocks(x[..., :-3], tau, bits, cells)
            _STATE["recon"] = feat_q.detach()
            x = torch.cat([feat_q, prior], dim=-1)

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
        keep = _STATE["keep"]
        if keep is not None:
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
    print("[v2xvit_blockmask_v2] patched V2XTEncoder.forward（含截断/量化）", flush=True)


def _quantize_blocks(feat, tau, bits, cells):
    """对 (B,L,H,W,C) 逐块做：相对阈值截断 → 对称量化 → 反量化。"""
    B, L, H, W, C = feat.shape
    key = (B, L, H, W, C, cells)
    geo = _BLOCK_CACHE.get(key)
    if geo is None:
        ph = (cells - H % cells) % cells
        pw = (cells - W % cells) % cells
        geo = (ph, pw, (H + ph) // cells, (W + pw) // cells)
        _BLOCK_CACHE[key] = geo
    ph, pw, nb_h, nb_w = geo
    x = F.pad(feat, (0, 0, 0, pw, 0, ph)) if (ph or pw) else feat
    H2, W2 = x.shape[2], x.shape[3]
    # (B,L,nb_h,cells,nb_w,cells,C) -> (B,L,nb_h,nb_w,cells,cells,C)
    blk = x.view(B, L, nb_h, cells, nb_w, cells, C).permute(0, 1, 2, 4, 3, 5, 6)
    amax = blk.abs().amax(dim=(4, 5, 6), keepdim=True).clamp(min=1e-8)
    if tau > 0:
        blk = torch.where(blk.abs() < tau * amax, torch.zeros_like(blk), blk)
    if bits and bits > 0:
        levels = float(2 ** (bits - 1) - 1)
        scale = amax / levels
        blk = (blk / scale).round().clamp(-levels, levels) * scale
    out = blk.permute(0, 1, 2, 4, 3, 5, 6).reshape(B, L, H2, W2, C)
    return out[:, :, :H, :W]


def set_quant(tau=0.0, bits=8, cells=24):
    _STATE["quant"] = (float(tau), int(bits), int(cells))


def clear_quant():
    _STATE["quant"] = None


def set_blocks(keep):
    _STATE["keep"] = keep


def clear_blocks():
    _STATE["keep"] = None


def last_feat():
    return _STATE["feat"]


def last_recon():
    """最近一次截断/量化重建后的特征（不含 prior 3 维）。"""
    return _STATE["recon"]


def block_bytes(t, tau=0.0):
    """单块包字节 = 截断 + INT8 + zlib + 4 字节块索引头。"""
    if t.numel() == 0:
        return 0
    a = float(t.abs().max())
    if a == 0.0:
        return 4
    scale = max(a / 127.0, 1e-8)
    if tau > 0:
        t = torch.where(t.abs() < tau * a, torch.zeros_like(t), t)
    qq = (t / scale).round().clamp(-127, 127).to(torch.int8)
    return len(zlib.compress(qq.contiguous().cpu().numpy().tobytes(), 6)) + 4

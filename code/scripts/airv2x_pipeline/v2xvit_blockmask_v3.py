#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2XViT 块级掩码 + 截断/量化重建注入（PIJWM 2.2.0 起用 v3）

相对 v2 的两处口径修正（GPT/Gemini 2026-11-29 评审指出，研究者认可）：
  1. **ego（0 号源）不做量化**：ego 是本地源，不上行传输，接收端不做反量化。
     v2 把 7 个源一起量化，等于给自车降质，压低了所有策略的基线。
  2. **字节口径包含 scale**：接收端要反量化必须有每块 amax（float32, 4 B），
     v2 的 block_bytes 只算了 zlib 数据 + 4 B 索引头。v3 默认头 8 B
     （4 B 块索引 + 4 B amax），与真实协议一致。

接口（与 v2 兼容，新增参数都有默认值）：
    set_quant(tau=0.0, bits=8, cells=24, skip_ego=True)
    block_bytes(t, tau=0.0, header_bytes=8)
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

        q = _STATE["quant"]
        if q is not None:
            tau, bits, cells, skip_ego = q
            prior = x[..., -3:]
            feat = x[..., :-3]
            if skip_ego and feat.shape[1] > 1:
                ego = feat[:, :1]
                rest = _quantize_blocks(feat[:, 1:], tau, bits, cells)
                feat_q = torch.cat([ego, rest], dim=1)
            else:
                feat_q = _quantize_blocks(feat, tau, bits, cells)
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
    print("[v2xvit_blockmask_v3] patched V2XTEncoder.forward（ego 不量化 + 头 8 B）", flush=True)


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


def set_quant(tau=0.0, bits=8, cells=24, skip_ego=True):
    _STATE["quant"] = (float(tau), int(bits), int(cells), bool(skip_ego))


def clear_quant():
    _STATE["quant"] = None


def set_blocks(keep):
    _STATE["keep"] = keep


def clear_blocks():
    _STATE["keep"] = None


def last_feat():
    return _STATE["feat"]


def last_recon():
    """最近一次截断/量化重建后的特征（不含 prior 3 维；ego 原样返回）。"""
    return _STATE["recon"]


def block_bytes(t, tau=0.0, header_bytes=8):
    """单块包字节 = 截断 + INT8 + zlib + 头（默认 8 B：4 B 索引 + 4 B amax）。"""
    if t.numel() == 0:
        return 0
    a = float(t.abs().max())
    if a == 0.0:
        return header_bytes
    scale = max(a / 127.0, 1e-8)
    if tau > 0:
        t = torch.where(t.abs() < tau * a, torch.zeros_like(t), t)
    qq = (t / scale).round().clamp(-127, 127).to(torch.int8)
    return len(zlib.compress(qq.contiguous().cpu().numpy().tobytes(), 6)) + header_bytes

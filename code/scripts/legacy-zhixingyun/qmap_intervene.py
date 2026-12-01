#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1.8：质量映射（Quality Mapping）配对干预实验脚本。

设计目标：
  在「l2 基线块集合」（每个远端智能体按块内局部能量选取前 r=30% 的 BEV 特征块，
  ego 本地块恒全保留）上，对每个抽样帧施加 6 种发送端可实现的块级干预，
  批量前向推理并落盘逐帧 TP / FP / score / GT（IoU 0.3 / 0.5 / 0.7），
  供 `analyze.py` 计算数据集级 AP、分块 bootstrap 95% CI 与成本归一化边际效用。

6 种干预（均为配对比较，同帧共享一次基线推理）：
  1. del_high  : 从已选远端块的高能量分位（top 1/3）随机删 1 块
  2. del_low   : 从已选远端块的低能量分位（bottom 1/3）随机删 1 块
  3. add_rand  : 从未选远端块中按高/中/低能量分位分层抽样随机补 1 块
  4. add_lowq  : 从未选远端块的低能量分位（bottom 1/3）随机补 1 块
  5. swap      : 同预算换块（按高/中/低能量分位分层：删 1 个已选块 + 补 1 个未选块）
  6. group2x2  : 按高/中/低能量分位分层删 1 个 2x2 空间邻域块组（优先 4 块全已选）

===========================================================================
【防信息泄漏硬约束（三方共识，严禁违反）】
  所有基线选块与干预块抽样**只能使用发送端在传输前可得的局部信息**
  （BEV 特征块内能量、非空标记、空间网格坐标与智能体有效掩码）。
  **严禁使用真值框（GT）、检测输出（pred boxes / scores）或未来帧信息**
  参与选块或筛选干预候选块。GT 仅用于推理后的 TP/FP 评测。
===========================================================================

已知工程坑及本脚本规避方式：
  1. 官方 AP（opencood/utils/eval_utils.calculate_ap）不是全局排序：每帧内按分数
     降序排好后按帧顺序拼接累加。本脚本对每帧独立调用官方 caluclate_tp_fp，并按
     同样降序落盘 score，不改变官方语义。
  2. eval_final_results 会原地累加修改 fp/tp：本脚本对每个（帧，变体）构造独立字典，
     落盘 JSON 在任何汇总计算之前完成，绝不调用会原地污染数据的函数。
  3. 逐帧 GT 为空时不得传 None：统一规范化为 (0, 8, 3) 空张量，并在空 GT 分支直接
     将全部预测记为 FP，避免下游形状或空数组报错。
  4. V2XViT 的 com_mask 为浮点张量 (B, H, W, 1, L)：块掩码必须采用浮点相乘
       k = keep.permute(0, 2, 3, 1).unsqueeze(3).to(com_mask.dtype)
       com_mask = com_mask * k
     严禁使用按位与 `&`。
  5. OpenCOOD 的 post_process 在测试模式要求 batch_size == 1：本脚本在 V2XTEncoder
     内部把单帧预融合特征 (1, L, H, W, C) 扩展到 batch size M，与 M 个干预掩码组成
     batch 一次性跑完融合层与检测头，再按样本切片逐个送入 post_process；若云端检测头
     对 M > 1 抛出异常或 OOM，自动回退为 B = 1 逐个执行且仍复用已加载的帧与特征。
  6. 等间隔抽帧：默认自动计算 stride = max(1, total // frames)，避免取前 N 帧
     （前 300 帧 AP 仅 22.75，被远目标主导，会产生严重采样偏差）。

用法示例：
  # 本地合成数据端到端自检（无需 GPU 与 AirV2X 数据）
  python intervene.py --synthetic --out synth_intervene.json

  # 云端真实数据 12 帧等间隔试点
  python intervene.py --frames 12 --stride 100 --ratio 0.3 --seed 0 \\
      --batch-size 7 --out /root/ckpt/qmap_pilot_12f.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

BLOCK_DEFAULT = 12
THRESHOLDS = (0.3, 0.5, 0.7)
INTERVENTION_NAMES = (
    "del_high",
    "del_low",
    "add_rand",
    "add_lowq",
    "swap",
    "group2x2",
)
STRATA_CYCLE = ("low", "mid", "high")


# ============================================================================
# 1. 发送端可得特征统计与选块（严禁读取 GT / 检测结果 / 未来帧）
# ============================================================================

def blocks_of(h: int, w: int, block_size: int) -> Tuple[int, int]:
    """计算空间尺寸 (H, W) 在块大小 block_size 下的块网格维度 (nb_h, nb_w)。"""
    return (h + block_size - 1) // block_size, (w + block_size - 1) // block_size


def expand_block_mask(
    keep_blocks: torch.Tensor,
    h: int,
    w: int,
    block_size: int,
) -> torch.Tensor:
    """将块级布尔掩码 (M, L, nb_h, nb_w) 展开并裁切到像素级 (M, L, H, W)。"""
    return (
        keep_blocks.repeat_interleave(block_size, dim=2)
        .repeat_interleave(block_size, dim=3)[:, :, :h, :w]
    )


def compute_sender_block_stats(
    feat: torch.Tensor,
    nb_h: int,
    nb_w: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """仅基于发送端本地 BEV 特征计算块内能量与非空占比。

    防泄漏说明：输入 feat 仅为融合前各智能体自身特征 (1, L, H, W, C)，
    不包含任何真值框、预测结果或未来帧信息。

    返回：
      energy : (L, nb_h, nb_w) float32，前 min(256, C_feat) 通道平均绝对值
               （与 eval_blocks_v2.py 的 l2 打分口径完全一致）
      nonzero: (L, nb_h, nb_w) float32，块内非零空间格占比
    """
    assert feat.ndim == 5 and feat.shape[0] == 1, f"期望 feat 形状 (1,L,H,W,C)，实得 {tuple(feat.shape)}"
    _, num_agents, h, w, c_total = feat.shape
    # V2XViT 输入末 3 维为 prior_encoding (velocity, dt, infra)，特征通道取其之前
    c_feat = min(256, c_total - 3) if c_total > 3 else c_total
    f_abs = feat[0, :, :, :, :c_feat].abs().mean(dim=-1)          # (L, H, W)
    nz_map = (feat[0, :, :, :, :c_feat].abs().sum(dim=-1) > 0).float()

    energy = torch.zeros(num_agents, nb_h, nb_w, device=feat.device, dtype=torch.float32)
    nonzero = torch.zeros(num_agents, nb_h, nb_w, device=feat.device, dtype=torch.float32)
    for bh in range(nb_h):
        sh = slice(bh * block_size, min((bh + 1) * block_size, h))
        for bw in range(nb_w):
            sw = slice(bw * block_size, min((bw + 1) * block_size, w))
            energy[:, bh, bw] = f_abs[:, sh, sw].mean(dim=(-2, -1))
            nonzero[:, bh, bw] = nz_map[:, sh, sw].mean(dim=(-2, -1))
    return energy, nonzero


def build_l2_baseline_mask(
    energy: torch.Tensor,
    ratio: float,
) -> torch.Tensor:
    """构建 l2 基线块掩码 (L, nb_h, nb_w) bool。

    口径与 eval_blocks_v2.py 保持一致：
      - ego（索引 0）恒全保留（本地接收端，不经无线链路传输）
      - 每个远端智能体（li >= 1）各自保留能量最高的 k = max(1, round(total * ratio)) 块
    """
    num_agents, nb_h, nb_w = energy.shape
    total = nb_h * nb_w
    k = max(1, min(total, int(round(total * ratio))))
    keep = torch.zeros(num_agents, nb_h, nb_w, dtype=torch.bool, device=energy.device)
    keep[0] = True
    for li in range(1, num_agents):
        flat = energy[li].reshape(-1)
        topk_idx = torch.topk(flat, k=k, largest=True, sorted=True).indices
        keep[li].reshape(-1)[topk_idx] = True
    return keep


def split_tertiles(items: List[Tuple[float, Any]]) -> Dict[str, List[Tuple[float, Any]]]:
    """将 (score, payload) 列表按 score 升序切成 low / mid / high 三个等量分位桶。

    注：严格按确定性键排序，避免相同能量值因字典/集合遍历顺序导致跨运行漂移。
    """
    if not items:
        return {"low": [], "mid": [], "high": []}
    ordered = sorted(items, key=lambda x: (x[0], x[1]))
    n = len(ordered)
    if n == 1:
        return {"low": ordered[:], "mid": ordered[:], "high": ordered[:]}
    if n == 2:
        return {"low": [ordered[0]], "mid": ordered[:], "high": [ordered[1]]}
    c1 = n // 3
    c2 = (2 * n) // 3
    return {
        "low": ordered[:c1],
        "mid": ordered[c1:c2],
        "high": ordered[c2:],
    }


def _pick_from_tertile(
    buckets: Dict[str, List[Tuple[float, Any]]],
    target_stratum: str,
    rng: random.Random,
) -> Tuple[Optional[Tuple[float, Any]], str]:
    """优先从指定分位桶等概率抽样；若该桶为空则按最近邻桶回退并返回实际分位名。"""
    fallback_order = {
        "low": ("low", "mid", "high"),
        "mid": ("mid", "low", "high"),
        "high": ("high", "mid", "low"),
    }[target_stratum]
    for name in fallback_order:
        cand = buckets.get(name, [])
        if cand:
            return rng.choice(cand), name
    return None, target_stratum


def plan_frame_interventions(
    base_keep: torch.Tensor,
    energy: torch.Tensor,
    nonzero: torch.Tensor,
    agent_mask: Optional[torch.Tensor],
    frame_step: int,
    rng: random.Random,
) -> List[Tuple[str, torch.Tensor, Dict[str, Any]]]:
    """为单帧规划全部 6 种干预，返回 [(name, keep_mask_(L,nb_h,nb_w), meta), ...]。

    防泄漏保证：本函数仅访问 `base_keep`、`energy`、`nonzero`、`agent_mask`（全部为
    发送端/通信层已知信息）与显式随机种子 `rng`，完全不接触 GT、检测框或未来帧。

    分层抽样设计：
      - `del_high` : 从已选块 high 分位（top 1/3）随机抽 1 块（不固定挑第 1 名，避开极值选择偏差）
      - `del_low`  : 从已选块 low 分位（bottom 1/3）随机抽 1 块
      - `add_rand` : 跨帧均衡轮换 low/mid/high 分位，从未选块对应分位随机抽 1 块
      - `add_lowq` : 从未选块 low 分位（优先非空未选块，无则全未选块）随机抽 1 块
      - `swap`     : 跨帧均衡轮换 low/mid/high 分位，删 1 个该分位已选块并补 1 个该分位未选块（优先同源）
      - `group2x2` : 跨帧均衡轮换 low/mid/high 分位，从候选 2x2 邻域窗（优先含 4 个已选块）中删整组
    """
    num_agents, nb_h, nb_w = base_keep.shape
    base_cpu = base_keep.detach().cpu().numpy()
    en_cpu = energy.detach().cpu().numpy()
    nz_cpu = nonzero.detach().cpu().numpy()

    # 识别当前帧有效远端智能体（仅依赖 agent_mask 与发送端局部非空特征）
    if agent_mask is not None:
        am = agent_mask.detach().cpu().reshape(-1).numpy()
        valid_remote = [li for li in range(1, num_agents) if li < len(am) and am[li] > 0]
    else:
        valid_remote = list(range(1, num_agents))
    if not valid_remote:
        valid_remote = list(range(1, num_agents))

    nonempty_remote = [li for li in valid_remote if float(en_cpu[li].sum()) > 0.0]
    active_remote = nonempty_remote if nonempty_remote else valid_remote

    # 收集候选已选块 S 与未选块 U
    selected_all: List[Tuple[float, Tuple[int, int, int]]] = []
    selected_nz: List[Tuple[float, Tuple[int, int, int]]] = []
    unselected_all: List[Tuple[float, Tuple[int, int, int]]] = []
    unselected_nz: List[Tuple[float, Tuple[int, int, int]]] = []

    for li in active_remote:
        for bh in range(nb_h):
            for bw in range(nb_w):
                e_val = float(en_cpu[li, bh, bw])
                is_nz = float(nz_cpu[li, bh, bw]) > 0.0
                coord = (li, bh, bw)
                if bool(base_cpu[li, bh, bw]):
                    selected_all.append((e_val, coord))
                    if is_nz:
                        selected_nz.append((e_val, coord))
                else:
                    unselected_all.append((e_val, coord))
                    if is_nz:
                        unselected_nz.append((e_val, coord))

    # 若非空候选足够（>=3），按非空池划分能量分位，避免大量零填充块淹没分位边界
    sel_pool = selected_nz if len(selected_nz) >= 3 else selected_all
    unsel_pool_lowq = unselected_nz if len(unselected_nz) >= 3 else unselected_all
    unsel_pool_all = unselected_all

    sel_buckets = split_tertiles(sel_pool)
    unsel_all_buckets = split_tertiles(unsel_pool_all)
    unsel_lowq_buckets = split_tertiles(unsel_pool_lowq)

    # 每 3 帧一个均衡分层循环，保证即使 12 帧试点也在 low/mid/high 三个分位各得 4 帧
    stratum_add_rand = STRATA_CYCLE[(frame_step + 0) % 3]
    stratum_swap = STRATA_CYCLE[(frame_step + 1) % 3]
    stratum_group = STRATA_CYCLE[(frame_step + 2) % 3]

    plans: List[Tuple[str, torch.Tensor, Dict[str, Any]]] = []

    # 1) del_high：删一个已选高能量块（top 1/3 分位内随机抽样）
    m_dh = base_keep.clone()
    pick_dh, strat_dh = _pick_from_tertile(sel_buckets, "high", rng)
    if pick_dh is not None:
        e_dh, (li, bh, bw) = pick_dh
        m_dh[li, bh, bw] = False
        meta_dh = {
            "type": "del_high",
            "energy_stratum": strat_dh,
            "agent_id": int(li),
            "removed_blocks": [[int(bh), int(bw)]],
            "added_blocks": [],
            "removed_energies": [round(float(e_dh), 6)],
            "added_energies": [],
            "target_energy": round(float(e_dh), 6),
            "k_effective": 1,
            "delta_budget_blocks": -1,
            "cost_unit": "per_block",
        }
    else:
        meta_dh = _empty_meta("del_high", "high", "per_block")
    plans.append(("del_high", m_dh, meta_dh))

    # 2) del_low：删一个已选低能量块（bottom 1/3 分位内随机抽样）
    m_dl = base_keep.clone()
    pick_dl, strat_dl = _pick_from_tertile(sel_buckets, "low", rng)
    if pick_dl is not None:
        e_dl, (li, bh, bw) = pick_dl
        m_dl[li, bh, bw] = False
        meta_dl = {
            "type": "del_low",
            "energy_stratum": strat_dl,
            "agent_id": int(li),
            "removed_blocks": [[int(bh), int(bw)]],
            "added_blocks": [],
            "removed_energies": [round(float(e_dl), 6)],
            "added_energies": [],
            "target_energy": round(float(e_dl), 6),
            "k_effective": 1,
            "delta_budget_blocks": -1,
            "cost_unit": "per_block",
        }
    else:
        meta_dl = _empty_meta("del_low", "low", "per_block")
    plans.append(("del_low", m_dl, meta_dl))

    # 3) add_rand：从未选块中按高/中/低分位分层随机补 1 块
    m_ar = base_keep.clone()
    pick_ar, strat_ar = _pick_from_tertile(unsel_all_buckets, stratum_add_rand, rng)
    if pick_ar is not None:
        e_ar, (li, bh, bw) = pick_ar
        m_ar[li, bh, bw] = True
        meta_ar = {
            "type": "add_rand",
            "energy_stratum": strat_ar,
            "agent_id": int(li),
            "removed_blocks": [],
            "added_blocks": [[int(bh), int(bw)]],
            "removed_energies": [],
            "added_energies": [round(float(e_ar), 6)],
            "target_energy": round(float(e_ar), 6),
            "k_effective": 1,
            "delta_budget_blocks": 1,
            "cost_unit": "per_block",
        }
    else:
        meta_ar = _empty_meta("add_rand", stratum_add_rand, "per_block")
    plans.append(("add_rand", m_ar, meta_ar))

    # 4) add_lowq：从未选块的低能量分位（bottom 1/3）随机补 1 块
    m_al = base_keep.clone()
    pick_al, strat_al = _pick_from_tertile(unsel_lowq_buckets, "low", rng)
    if pick_al is not None:
        e_al, (li, bh, bw) = pick_al
        m_al[li, bh, bw] = True
        meta_al = {
            "type": "add_lowq",
            "energy_stratum": strat_al,
            "agent_id": int(li),
            "removed_blocks": [],
            "added_blocks": [[int(bh), int(bw)]],
            "removed_energies": [],
            "added_energies": [round(float(e_al), 6)],
            "target_energy": round(float(e_al), 6),
            "k_effective": 1,
            "delta_budget_blocks": 1,
            "cost_unit": "per_block",
        }
    else:
        meta_al = _empty_meta("add_lowq", "low", "per_block")
    plans.append(("add_lowq", m_al, meta_al))

    # 5) swap：同预算换块（删 1 个已选块 + 补 1 个未选块，优先同智能体，按分位分层）
    m_sw = base_keep.clone()
    pick_sw_del, strat_sw_del = _pick_from_tertile(sel_buckets, stratum_swap, rng)
    pick_sw_add = None
    strat_sw_add = stratum_swap
    if pick_sw_del is not None:
        e_del, (li_del, bh_del, bw_del) = pick_sw_del
        # 优先在同一智能体的未选块中按同一分位抽样，保持逐源预算与总预算同时守恒
        same_agent_unsel = [
            item for item in unsel_pool_all if item[1][0] == li_del
        ]
        if same_agent_unsel:
            same_buckets = split_tertiles(same_agent_unsel)
            pick_sw_add, strat_sw_add = _pick_from_tertile(same_buckets, stratum_swap, rng)
        else:
            pick_sw_add, strat_sw_add = _pick_from_tertile(unsel_all_buckets, stratum_swap, rng)

    if pick_sw_del is not None and pick_sw_add is not None:
        e_del, (li_del, bh_del, bw_del) = pick_sw_del
        e_add, (li_add, bh_add, bw_add) = pick_sw_add
        m_sw[li_del, bh_del, bw_del] = False
        m_sw[li_add, bh_add, bw_add] = True
        meta_sw = {
            "type": "swap",
            "energy_stratum": strat_sw_del,
            "add_energy_stratum": strat_sw_add,
            "agent_id": int(li_del),
            "add_agent_id": int(li_add),
            "removed_blocks": [[int(bh_del), int(bw_del)]],
            "added_blocks": [[int(bh_add), int(bw_add)]],
            "removed_energies": [round(float(e_del), 6)],
            "added_energies": [round(float(e_add), 6)],
            "target_energy": round(float(e_del), 6),
            "k_effective": 1,
            "delta_budget_blocks": 0,
            "cost_unit": "per_budget",
        }
    else:
        meta_sw = _empty_meta("swap", stratum_swap, "per_budget")
    plans.append(("swap", m_sw, meta_sw))

    # 6) group2x2：删掉一个 2x2 邻域块组（优先 4 块全部已选；极小网格自动降级至可用最大邻域）
    m_g2 = base_keep.clone()
    win_h = min(2, nb_h)
    win_w = min(2, nb_w)
    cand_by_k: Dict[int, List[Tuple[float, Tuple[int, int, int, Tuple[Tuple[int, int], ...]]]]] = {}
    for li in active_remote:
        for bh in range(0, nb_h - win_h + 1):
            for bw in range(0, nb_w - win_w + 1):
                cells = tuple(
                    (bh + dh, bw + dw)
                    for dh in range(win_h)
                    for dw in range(win_w)
                )
                sel_cells = tuple(c for c in cells if bool(base_cpu[li, c[0], c[1]]))
                k_sel = len(sel_cells)
                if k_sel == 0:
                    continue
                mean_e = float(np.mean([en_cpu[li, r, c] for r, c in sel_cells]))
                cand_by_k.setdefault(k_sel, []).append((mean_e, (li, bh, bw, sel_cells)))

    if cand_by_k:
        best_k = max(cand_by_k.keys())
        g_buckets = split_tertiles(cand_by_k[best_k])
        pick_g, strat_g = _pick_from_tertile(g_buckets, stratum_group, rng)
        assert pick_g is not None
        mean_e, (li, bh0, bw0, sel_cells) = pick_g
        for r, c in sel_cells:
            m_g2[li, r, c] = False
        meta_g2 = {
            "type": "group2x2",
            "energy_stratum": strat_g,
            "agent_id": int(li),
            "window_origin": [int(bh0), int(bw0)],
            "window_shape": [int(win_h), int(win_w)],
            "removed_blocks": [[int(r), int(c)] for r, c in sel_cells],
            "added_blocks": [],
            "removed_energies": [round(float(en_cpu[li, r, c]), 6) for r, c in sel_cells],
            "added_energies": [],
            "target_energy": round(float(mean_e), 6),
            "k_effective": int(len(sel_cells)),
            "delta_budget_blocks": -int(len(sel_cells)),
            "cost_unit": "per_k_blocks",
        }
    else:
        meta_g2 = _empty_meta("group2x2", stratum_group, "per_k_blocks")
    plans.append(("group2x2", m_g2, meta_g2))

    return plans


def _empty_meta(name: str, stratum: str, cost_unit: str) -> Dict[str, Any]:
    return {
        "type": name,
        "energy_stratum": stratum,
        "agent_id": -1,
        "removed_blocks": [],
        "added_blocks": [],
        "removed_energies": [],
        "added_energies": [],
        "target_energy": 0.0,
        "k_effective": 0,
        "delta_budget_blocks": 0,
        "cost_unit": cost_unit,
    }


# ============================================================================
# 2. 批量块掩码注入器（适配真实 V2XViT，绝不使用 `&`）
# ============================================================================

class BatchedV2XMaskInjector:
    """挂钩 V2XTEncoder.forward，实现：
      1) 单次 backbone 后直接捕获 pre-fusion 特征 (1, L, H, W, C) 与 agent mask；
      2) 支持把同帧的 M 个干预掩码 (M, L, H, W) 拼成 batch 一次性跑完融合层与检测头；
      3) 块掩码严格采用浮点相乘：
           k = keep.permute(0, 2, 3, 1).unsqueeze(3).to(com_mask.dtype)
           com_mask = com_mask * k
    """

    def __init__(self) -> None:
        self.patched: bool = False
        self.last_feat: Optional[torch.Tensor] = None
        self.last_agent_mask: Optional[torch.Tensor] = None
        self.active_keep: Optional[torch.Tensor] = None  # (M, L, H, W) bool
        self.keep_callback: Optional[Any] = None

    def install_real(self) -> None:
        """幂等挂钩真实 AirV2X V2XTEncoder.forward。"""
        if self.patched:
            return
        from opencood.models.v2xvit_modules import v2xvit_basic as VB

        injector = self

        def encoder_forward(self_enc, x, mask, spatial_correction_matrix):
            # x: (B, L, H, W, C)
            injector.last_feat = x.detach()
            injector.last_agent_mask = mask.detach() if torch.is_tensor(mask) else None

            prior_encoding = x[..., -3:]
            feat = x[..., :-3]
            if self_enc.use_RTE:
                dt = prior_encoding[:, :, 0, 0, 1].to(torch.int)
                feat = self_enc.rte(feat, dt)
            feat = self_enc.sttf(feat, mask, spatial_correction_matrix)
            if not self_enc.use_roi_mask:
                com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
            else:
                from opencood.models.sub_modules.torch_transformation_utils import (
                    get_roi_and_cav_mask,
                )
                com_mask = get_roi_and_cav_mask(
                    feat.shape,
                    mask,
                    spatial_correction_matrix,
                    self_enc.discrete_ratio,
                    self_enc.downsample_rate,
                )

            # 若注册了即时规划回调，直接用本次捕获的预融合特征构建基线与干预掩码，省去冗余全传前向
            if injector.keep_callback is not None:
                keep = injector.keep_callback(injector.last_feat, injector.last_agent_mask)
            else:
                keep = injector.active_keep

            if keep is not None:
                m_batch = int(keep.shape[0])
                if feat.shape[0] == 1 and m_batch > 1:
                    feat = feat.expand(m_batch, -1, -1, -1, -1).contiguous()
                    prior_encoding = prior_encoding.expand(
                        m_batch, -1, -1, -1, -1
                    ).contiguous()
                    com_mask = com_mask.expand(m_batch, -1, -1, -1, -1).contiguous()

                # 已知坑规避：com_mask 形状为 (M, H, W, 1, L)，浮点相乘，禁用 `&`
                k = (
                    keep.permute(0, 2, 3, 1)
                    .unsqueeze(3)
                    .to(device=com_mask.device, dtype=com_mask.dtype)
                )
                if tuple(k.shape) != tuple(com_mask.shape):
                    raise RuntimeError(
                        f"块掩码形状 {tuple(k.shape)} 与 com_mask {tuple(com_mask.shape)} 不符"
                    )
                com_mask = com_mask * k

            for attn, ff in self_enc.layers:
                feat = attn(feat, mask=com_mask, prior_encoding=prior_encoding)
                feat = ff(feat) + feat
            return feat

        VB.V2XTEncoder.forward = encoder_forward
        self.patched = True
        print("[qmap] patched opencood.models.v2xvit_modules.v2xvit_basic.V2XTEncoder.forward",
              flush=True)

    def set_keep(self, keep: Optional[torch.Tensor]) -> None:
        self.keep_callback = None
        self.active_keep = keep

    def set_keep_callback(self, callback: Any) -> None:
        self.active_keep = None
        self.keep_callback = callback

    def clear(self) -> None:
        self.active_keep = None
        self.keep_callback = None


def slice_model_output(out: Any, index: int, batch_m: int) -> Any:
    """将 batch_size=M 的模型输出安全切片为单样本 batch_size=1，供 post_process 使用。"""
    if torch.is_tensor(out):
        if out.ndim >= 1 and out.shape[0] == batch_m:
            return out[index : index + 1]
        return out
    if isinstance(out, dict):
        return {k: slice_model_output(v, index, batch_m) for k, v in out.items()}
    if isinstance(out, list):
        return [slice_model_output(v, index, batch_m) for v in out]
    if isinstance(out, tuple):
        return tuple(slice_model_output(v, index, batch_m) for v in out)
    return out


# ============================================================================
# 3. 逐帧评测记录（显式空 GT 防护 + 降序 score 对齐 + 无原地污染）
# ============================================================================

def _extract_sorted_scores(det_scores: Any) -> List[float]:
    if det_scores is None:
        return []
    arr = det_scores.detach().cpu().numpy() if torch.is_tensor(det_scores) else np.asarray(det_scores)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return []
    order = np.argsort(-arr, kind="stable")
    return [round(float(x), 6) for x in arr[order].tolist()]


def _normalize_gt_boxes(gt_boxes: Any) -> Tuple[Optional[torch.Tensor], int]:
    """确保空 GT 始终转为 (0, 8, 3) 空张量而不是 None，避免下游形状错误。"""
    if gt_boxes is None:
        return torch.zeros((0, 8, 3), dtype=torch.float32), 0
    if torch.is_tensor(gt_boxes):
        if gt_boxes.numel() == 0 or gt_boxes.shape[0] == 0:
            return torch.zeros((0, 8, 3), dtype=gt_boxes.dtype, device=gt_boxes.device), 0
        return gt_boxes, int(gt_boxes.shape[0])
    arr = np.asarray(gt_boxes)
    if arr.size == 0 or arr.shape[0] == 0:
        return torch.zeros((0, 8, 3), dtype=torch.float32), 0
    return torch.from_numpy(arr), int(arr.shape[0])


def record_single_real(
    eval_utils_mod: Any,
    res: Sequence[Any],
) -> Dict[str, Dict[str, Any]]:
    """对真实 OpenCOOD post_process 输出计算单帧逐阈值 TP/FP/score/gt。

    每次构造全新字典调用 caluclate_tp_fp，彻底杜绝 eval_final_results 原地累加污染。
    """
    det_boxes = res[0]
    det_scores = res[1]
    gt_raw = res[4] if len(res) >= 5 else res[3]
    gt_boxes, gt_count = _normalize_gt_boxes(gt_raw)
    sorted_scores = _extract_sorted_scores(det_scores)
    n_det = len(sorted_scores)

    rec: Dict[str, Dict[str, Any]] = {}
    # 显式空 GT 或空预测分支：避免空数组传入 polygon/IoU 导致形状崩溃
    if gt_count == 0 or det_boxes is None or n_det == 0:
        tp_list = [0] * n_det
        fp_list = [1] * n_det
        for th in THRESHOLDS:
            rec[str(th)] = {
                "tp": list(tp_list),
                "fp": list(fp_list),
                "score": list(sorted_scores),
                "gt": int(gt_count),
            }
        return rec

    for th in THRESHOLDS:
        local_stat = {th: {"tp": [], "fp": [], "gt": 0, "score": []}}
        eval_utils_mod.caluclate_tp_fp(det_boxes, det_scores, gt_boxes, local_stat, th)
        tp_vals = [int(v) for v in local_stat[th]["tp"]]
        fp_vals = [int(v) for v in local_stat[th]["fp"]]
        sc_vals = sorted_scores[: len(tp_vals)]
        if len(sc_vals) != len(tp_vals):
            sc_vals = [round(float(x), 6) for x in local_stat[th].get("score", [])]
        rec[str(th)] = {
            "tp": tp_vals,
            "fp": fp_vals,
            "score": sc_vals,
            "gt": int(gt_count),
        }
    return rec


def _bev_iou_axis_aligned(box_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """计算单个 2D 框 [x1, y1, x2, y2] 与一组 2D 框 (K, 4) 的 BEV IoU（用于合成模式自检）。"""
    if boxes_b.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    xx1 = np.maximum(box_a[0], boxes_b[:, 0])
    yy1 = np.maximum(box_a[1], boxes_b[:, 1])
    xx2 = np.minimum(box_a[2], boxes_b[:, 2])
    yy2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def match_tp_fp_bev(
    det_boxes_xyxy: np.ndarray,
    det_scores: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """复刻官方 eval_utils.caluclate_tp_fp 的单帧贪心匹配逻辑（用于合成数据端到端测试）。"""
    gt_boxes = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    det_boxes = np.asarray(det_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    gt_count = int(gt_boxes.shape[0])

    if det_boxes.shape[0] == 0 or scores.size == 0:
        return {
            str(th): {"tp": [], "fp": [], "score": [], "gt": gt_count}
            for th in THRESHOLDS
        }

    order = np.argsort(-scores, kind="stable")
    det_sorted = det_boxes[order]
    sc_sorted = [round(float(x), 6) for x in scores[order].tolist()]

    if gt_count == 0:
        n_det = len(sc_sorted)
        return {
            str(th): {"tp": [0] * n_det, "fp": [1] * n_det, "score": list(sc_sorted), "gt": 0}
            for th in THRESHOLDS
        }

    rec: Dict[str, Dict[str, Any]] = {}
    for th in THRESHOLDS:
        alive = list(range(gt_count))
        tp: List[int] = []
        fp: List[int] = []
        for i in range(det_sorted.shape[0]):
            if not alive:
                tp.append(0)
                fp.append(1)
                continue
            ious = _bev_iou_axis_aligned(det_sorted[i], gt_boxes[alive])
            best_j = int(np.argmax(ious))
            if float(ious[best_j]) >= th:
                tp.append(1)
                fp.append(0)
                alive.pop(best_j)
            else:
                tp.append(0)
                fp.append(1)
        rec[str(th)] = {
            "tp": tp,
            "fp": fp,
            "score": list(sc_sorted),
            "gt": gt_count,
        }
    return rec


# ============================================================================
# 4. 等间隔抽帧工具（禁止静默取前 N 帧）
# ============================================================================

def select_frame_indices(total_n: int, frames: int, stride: int) -> Tuple[List[int], int]:
    """按等间隔抽帧，避免取前 N 帧造成的远目标采样偏差。

    规则：
      - 若 stride > 0：按 range(0, total_n, stride) 抽样，若 frames > 0 则截断前 frames 帧；
      - 若 stride <= 0 且 frames > 0：自动计算 eff_stride = max(1, total_n // frames)，
        全范围等间隔取 frames 帧；
      - 若 stride <= 0 且 frames <= 0：取全部 total_n 帧。
    """
    if total_n <= 0:
        return [], 1
    if stride > 0:
        idxs = list(range(0, total_n, stride))
        if frames > 0:
            idxs = idxs[:frames]
        return idxs, stride
    if frames > 0:
        n_req = min(frames, total_n)
        eff_stride = max(1, total_n // n_req)
        idxs = list(range(0, total_n, eff_stride))[:n_req]
        return idxs, eff_stride
    return list(range(total_n)), 1


# ============================================================================
# 5. 数据加载辅助（仅真实模式）
# ============================================================================

class IndexedDataset(torch.utils.data.Dataset):
    """包装索引，使 DataLoader 多进程 worker 承担读盘与体素化开销。"""

    def __init__(self, ds: Any, idxs: Sequence[int]) -> None:
        self.ds = ds
        self.idxs = list(idxs)

    def __len__(self) -> int:
        return len(self.idxs)

    def __getitem__(self, i: int):
        j = self.idxs[i]
        return j, self.ds[j]


def to_device(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, list) and obj and torch.is_tensor(obj[0]):
        return [x.to(dev, non_blocking=True) for x in obj]
    return obj


# ============================================================================
# 6. 极小合成环境（端到端验证形状、索引、批量掩码、空 GT、确定性）
# ============================================================================

class SyntheticV2XModel(nn.Module):
    """极简 PyTorch 协同融合检测模型，用于无 GPU/无云端数据时的端到端流程验证。

    忠实复刻真实 V2XViT 的张量接口与掩码乘法：
      - 输入特征 x: (1, L, H, W, C+3)
      - 通信掩码 com_mask: (M, H, W, 1, L) float32
      - 块掩码注入: k = keep.permute(0, 2, 3, 1).unsqueeze(3).to(com_mask.dtype); com_mask = com_mask * k
      - 输出批量解码结果 (M, ...)，逐样本切片评测。
    """

    def __init__(self, feat_dim: int = 8) -> None:
        super().__init__()
        self.feat_dim = feat_dim

    def forward(
        self,
        x: torch.Tensor,
        agent_mask: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (1, L, H, W, C+3), agent_mask: (1, L)
        feat = x[..., :-3]                                           # (1, L, H, W, C)
        _, num_agents, h, w, _ = feat.shape
        com_mask = (
            agent_mask.to(dtype=feat.dtype)
            .unsqueeze(1)
            .unsqueeze(2)
            .unsqueeze(3)
            .expand(1, h, w, 1, num_agents)
            .contiguous()
        )                                                            # (1, H, W, 1, L)
        if keep is not None:
            m_batch = int(keep.shape[0])
            feat = feat.expand(m_batch, -1, -1, -1, -1).contiguous()
            com_mask = com_mask.expand(m_batch, -1, -1, -1, -1).contiguous()
            # 严格浮点相乘（同真实 V2XTEncoder 注入逻辑）
            k = (
                keep.permute(0, 2, 3, 1)
                .unsqueeze(3)
                .to(device=com_mask.device, dtype=com_mask.dtype)
            )
            assert tuple(k.shape) == tuple(com_mask.shape), (
                f"合成 com_mask 形状不符: {tuple(k.shape)} vs {tuple(com_mask.shape)}"
            )
            com_mask = com_mask * k

        # 基于 com_mask 的多智能体加权融合（缺失块权重恒为 0）
        weights = com_mask.squeeze(3).permute(0, 3, 1, 2).unsqueeze(-1)  # (M, L, H, W, 1)
        denom = weights.sum(dim=1).clamp(min=1.0)                        # (M, H, W, 1)
        fused = (feat * weights).sum(dim=1) / denom                      # (M, H, W, C)
        return fused


def generate_synthetic_frames(
    num_frames: int,
    num_gt: int,
    num_agents: int,
    nb_h: int,
    nb_w: int,
    block_size: int,
    seed: int,
    include_empty_gt_frame: bool = False,
) -> List[Dict[str, Any]]:
    """构造极小合成多智能体 BEV 场景，含真实几何目标、局部特征能量与噪声背景块。"""
    rng = np.random.default_rng(seed + 7919)
    h = nb_h * block_size
    w = nb_w * block_size
    c_feat = 8
    frames: List[Dict[str, Any]] = []

    for f_idx in range(num_frames):
        # 通道 0 = 目标信号强度，通道 1 = 噪声干扰强度，通道 2..7 = 局部上下文，末 3 维 = prior
        x = np.zeros((1, num_agents, h, w, c_feat + 3), dtype=np.float32)
        agent_mask = np.ones((1, num_agents), dtype=np.float32)

        n_gt_this = 0 if (include_empty_gt_frame and f_idx == num_frames - 1) else num_gt
        gt_boxes: List[List[float]] = []
        gt_cells: List[Tuple[int, int]] = []

        for g_idx in range(n_gt_this):
            bh = int(rng.integers(0, nb_h))
            bw = int(rng.integers(0, nb_w))
            cy = bh * block_size + float(rng.uniform(0.25, max(0.3, block_size - 0.25)))
            cx = bw * block_size + float(rng.uniform(0.25, max(0.3, block_size - 0.25)))
            half = 0.45 * block_size
            gt_boxes.append([cx - half, cy - half, cx + half, cy + half])
            gt_cells.append((bh, bw))

            sh = slice(bh * block_size, (bh + 1) * block_size)
            sw = slice(bw * block_size, (bw + 1) * block_size)
            # ego 只看得见约 30% 目标，其余由远端智能体提供高能量信号
            if g_idx % 3 == 0:
                x[0, 0, sh, sw, 0] += float(rng.uniform(0.9, 1.4))
            else:
                owner = 1 + (g_idx % max(1, num_agents - 1))
                x[0, owner, sh, sw, 0] += float(rng.uniform(1.0, 2.2))
                x[0, owner, sh, sw, 2:] += float(rng.uniform(0.2, 0.6))

        # 给远端添加部分中/低能量背景与误检干扰块（模拟噪声未选块，便于测出 add_lowq 效应）
        for li in range(1, num_agents):
            for bh in range(nb_h):
                for bw in range(nb_w):
                    sh = slice(bh * block_size, (bh + 1) * block_size)
                    sw = slice(bw * block_size, (bw + 1) * block_size)
                    if float(x[0, li, sh, sw, 0].sum()) == 0.0:
                        if rng.random() < 0.55:
                            noise_lvl = float(rng.uniform(0.05, 0.45))
                            x[0, li, sh, sw, 1] = noise_lvl
                            x[0, li, sh, sw, 2] = noise_lvl * 0.5

        frames.append(
            {
                "dataset_idx": f_idx,
                "x": torch.from_numpy(x),
                "agent_mask": torch.from_numpy(agent_mask),
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4),
                "gt_cells": gt_cells,
                "nb_h": nb_h,
                "nb_w": nb_w,
                "block_size": block_size,
            }
        )
    return frames


def decode_synthetic_detections(
    fused_single: torch.Tensor,
    frame_info: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """将融合后单样本 BEV 特征 (H, W, C) 解码为预测框与置信度（纯确定性函数）。"""
    fused_np = fused_single.detach().cpu().numpy()
    nb_h = frame_info["nb_h"]
    nb_w = frame_info["nb_w"]
    b = frame_info["block_size"]

    pred_boxes: List[List[float]] = []
    pred_scores: List[float] = []

    # 1) 对每个 GT 所在块，按融合后目标信号与干扰噪声计算检出置信度与定位偏移
    for idx_g, (bh, bw) in enumerate(frame_info["gt_cells"]):
        sh = slice(bh * b, (bh + 1) * b)
        sw = slice(bw * b, (bw + 1) * b)
        sig = float(fused_np[sh, sw, 0].mean())
        noi = float(fused_np[sh, sw, 1].mean())
        score = 1.0 / (1.0 + math.exp(-5.0 * (sig - 0.35 - 0.8 * noi)))
        if score >= 0.32:
            gt_b = frame_info["gt_boxes"][idx_g]
            # 信号越强定位越准；低信号时引入边界偏移使 IoU 落到 0.3~0.7 过渡区
            jitter = max(0.0, 0.38 - 0.32 * min(sig, 1.1)) * b
            pred_boxes.append([
                float(gt_b[0] + jitter),
                float(gt_b[1] + 0.5 * jitter),
                float(gt_b[2] + jitter),
                float(gt_b[3] + 0.5 * jitter),
            ])
            pred_scores.append(score)

    # 2) 背景干扰通道过高时产生误检（FP），使添加噪声未选块能真实影响 FP
    gt_cell_set = set(frame_info["gt_cells"])
    for bh in range(nb_h):
        for bw in range(nb_w):
            if (bh, bw) in gt_cell_set:
                continue
            sh = slice(bh * b, (bh + 1) * b)
            sw = slice(bw * b, (bw + 1) * b)
            noi = float(fused_np[sh, sw, 1].mean())
            if noi > 0.08:
                fp_score = float(min(0.85, 0.25 + 1.8 * noi))
                cy = (bh + 0.5) * b
                cx = (bw + 0.5) * b
                half = 0.4 * b
                pred_boxes.append([cx - half, cy - half, cx + half, cy + half])
                pred_scores.append(fp_score)

    if not pred_boxes:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(pred_boxes, dtype=np.float64), np.asarray(pred_scores, dtype=np.float64)


def run_synthetic_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """在极小合成数据上端到端跑通全部干预与批量前向逻辑。"""
    nb_h, nb_w = (int(v) for v in args.synth_grid.lower().split("x"))
    block_size = args.synth_block_size
    frames_data = generate_synthetic_frames(
        num_frames=args.synth_frames,
        num_gt=args.synth_gt,
        num_agents=args.synth_agents,
        nb_h=nb_h,
        nb_w=nb_w,
        block_size=block_size,
        seed=args.seed,
        include_empty_gt_frame=args.synth_empty_gt,
    )
    idxs, eff_stride = select_frame_indices(len(frames_data), args.frames, args.stride)
    model = SyntheticV2XModel(feat_dim=8).eval()
    rng = random.Random(args.seed)

    per_frame_records: List[Dict[str, Any]] = []
    t0 = time.time()
    eff_bs = max(1, int(args.batch_size))

    with torch.no_grad():
        for step, ds_idx in enumerate(idxs):
            fd = frames_data[ds_idx]
            x = fd["x"]
            am = fd["agent_mask"]
            _, num_agents, h, w, _ = x.shape

            energy, nonzero = compute_sender_block_stats(x, nb_h, nb_w, block_size)
            base_keep = build_l2_baseline_mask(energy, args.ratio)
            plans = plan_frame_interventions(base_keep, energy, nonzero, am, step, rng)

            # 组装 [base, del_high, del_low, add_rand, add_lowq, swap, group2x2] 批量前向
            # 基线只算一次，不重复计算
            variant_names = ["base"] + [p[0] for p in plans]
            variant_masks = [base_keep] + [p[1] for p in plans]
            variant_metas = {p[0]: p[2] for p in plans}

            fused_list: List[torch.Tensor] = []
            for start in range(0, len(variant_masks), eff_bs):
                chunk_masks = torch.stack(variant_masks[start : start + eff_bs], dim=0)
                keep_px = expand_block_mask(chunk_masks, h, w, block_size)
                fused_chunk = model(x, am, keep=keep_px)  # (M_chunk, H, W, C)
                for j in range(fused_chunk.shape[0]):
                    fused_list.append(fused_chunk[j])

            base_det, base_sc = decode_synthetic_detections(fused_list[0], fd)
            base_rec = match_tp_fp_bev(base_det, base_sc, fd["gt_boxes"])

            inter_recs: Dict[str, Any] = {}
            for k_idx, name in enumerate(variant_names[1:], start=1):
                det_b, det_s = decode_synthetic_detections(fused_list[k_idx], fd)
                r_dict = match_tp_fp_bev(det_b, det_s, fd["gt_boxes"])
                inter_recs[name] = {"meta": variant_metas[name], **r_dict}

            per_frame_records.append(
                {
                    "step": int(step),
                    "dataset_idx": int(ds_idx),
                    "grid_shape": [int(nb_h), int(nb_w)],
                    "num_agents": int(num_agents),
                    "num_active_remote": int(max(0, num_agents - 1)),
                    "baseline_kept_blocks": int(base_keep.sum().item()),
                    "baseline_total_blocks": int(base_keep.numel()),
                    "baseline_keep_ratio": round(
                        float(base_keep.sum().item()) / max(1, int(base_keep.numel())), 4
                    ),
                    "base": base_rec,
                    "interventions": inter_recs,
                }
            )

    elapsed_s = time.time() - t0
    return {
        "schema_version": "pijwm_qmap_intervene_v1",
        "mode": "synthetic",
        "config": {
            "cfg": "synthetic",
            "ckpt": "synthetic",
            "ratio": float(args.ratio),
            "block_size": int(block_size),
            "seed": int(args.seed),
            "frames_requested": int(args.frames),
            "stride_requested": int(args.stride),
            "effective_stride": int(eff_stride),
            "batch_size": int(args.batch_size),
            "effective_batch_size": int(eff_bs),
            "total_dataset_frames": int(len(frames_data)),
            "selected_indices": [int(i) for i in idxs],
            "interventions": list(INTERVENTION_NAMES),
            "thresholds": list(THRESHOLDS),
            "sender_only_selection_guarantee": True,
            "synth_grid": args.synth_grid,
            "synth_gt": int(args.synth_gt),
            "synth_agents": int(args.synth_agents),
            "synth_empty_gt": bool(args.synth_empty_gt),
        },
        "elapsed_s": round(elapsed_s, 4),
        "frames": len(per_frame_records),
        "per_frame": per_frame_records,
    }


# ============================================================================
# 7. 真实云端 AirV2X + V2XViT 执行模式
# ============================================================================

def run_real_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """在云端真实 AirV2X 数据与冻结 V2XViT 权重上执行配对干预实验。"""
    for p in (args.code_dir, "/root"):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    import opencood.hypes_yaml.yaml_utils as yu
    import opencood.utils.eval_utils as eval_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.tools.train_utils import create_model
    from torch.utils.data import DataLoader

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[qmap] 权重加载完成：缺失 {len(miss)}，多余 {len(unexp)}", flush=True)
    assert len(miss) == 0 and len(unexp) == 0, f"权重不匹配: miss={len(miss)}, unexp={len(unexp)}"

    injector = BatchedV2XMaskInjector()
    injector.install_real()

    total_n = len(ds)
    idxs, eff_stride = select_frame_indices(total_n, args.frames, args.stride)
    n = len(idxs)
    print(
        f"[qmap] 总帧数={total_n}，本次抽帧={n}（requested_stride={args.stride}, "
        f"effective_stride={eff_stride}，避免前 N 帧远目标偏差）\n"
        f"[qmap] 选中帧索引={idxs[:15]}{'...' if len(idxs) > 15 else ''}\n"
        f"[qmap] ratio={args.ratio}, block_size={args.block_size}, "
        f"batch_size={args.batch_size}, seed={args.seed}",
        flush=True,
    )

    loader = DataLoader(
        IndexedDataset(ds, idxs),
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(dev.type == "cuda"),
        prefetch_factor=2 if args.workers else None,
        persistent_workers=bool(args.workers),
        collate_fn=lambda b: b[0],
    )

    rng = random.Random(args.seed)
    eff_bs = max(1, int(args.batch_size))
    fallback_warned = False
    per_frame_records: List[Dict[str, Any]] = []
    t0 = time.time()

    with torch.no_grad():
        for step, (ds_idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_device(batch["ego"], dev)

            # 单次首轮前向即在 V2XTEncoder 入口捕获预融合特征、规划 l2 基线与 6 种干预，
            # 并立即按 eff_bs 拼 batch 跑完首个 chunk（当 eff_bs >= 7 时每帧仅调用 model 一次，
            # 基线只算一次且零冗余全传前向）。
            frame_state: Dict[str, Any] = {}

            def _plan_on_first_chunk(feat_x: torch.Tensor, am_x: Optional[torch.Tensor]) -> torch.Tensor:
                _, num_agents_l, h_l, w_l, _ = feat_x.shape
                nb_h_l, nb_w_l = blocks_of(h_l, w_l, args.block_size)
                # 仅用发送端局部能量构建 l2 基线与 6 种分层干预（禁止用 GT / 预测 / 未来帧）
                en_l, nz_l = compute_sender_block_stats(feat_x, nb_h_l, nb_w_l, args.block_size)
                bk_l = build_l2_baseline_mask(en_l, args.ratio)
                pl_l = plan_frame_interventions(bk_l, en_l, nz_l, am_x, step, rng)

                frame_state["num_agents"] = int(num_agents_l)
                frame_state["h"] = int(h_l)
                frame_state["w"] = int(w_l)
                frame_state["nb_h"] = int(nb_h_l)
                frame_state["nb_w"] = int(nb_w_l)
                frame_state["agent_mask"] = am_x
                frame_state["base_keep"] = bk_l
                frame_state["variant_names"] = ["base"] + [p[0] for p in pl_l]
                frame_state["variant_masks"] = [bk_l] + [p[1] for p in pl_l]
                frame_state["variant_metas"] = {p[0]: p[2] for p in pl_l}

                first_n = min(eff_bs, len(frame_state["variant_masks"]))
                frame_state["first_chunk_n"] = first_n
                chunk_m = torch.stack(frame_state["variant_masks"][:first_n], dim=0)
                return expand_block_mask(chunk_m, h_l, w_l, args.block_size)

            variant_recs: Dict[str, Dict[str, Any]] = {}
            pos = 0
            # 首轮尝试：单次调用同时完成特征捕获 + 首个 chunk（默认全部 7 变体）
            try:
                injector.set_keep_callback(_plan_on_first_chunk)
                out_first = model(batch["ego"])
                injector.clear()
                first_n = int(frame_state["first_chunk_n"])
                for j in range(first_n):
                    v_name = frame_state["variant_names"][j]
                    out_single = slice_model_output(out_first, j, first_n)
                    res = ds.post_process(batch, {"ego": out_single})
                    variant_recs[v_name] = record_single_real(eval_utils, res)
                pos = first_n
            except RuntimeError as exc:
                injector.clear()
                if "variant_masks" in frame_state and eff_bs > 1:
                    if not fallback_warned:
                        print(
                            f"[qmap][警告] 批量前向 (M={frame_state['first_chunk_n']}) 触发 RuntimeError "
                            f"({str(exc)[:100]})，自动降级为 batch_size=1（复用已规划掩码与已加载帧，基线仅跑一次）。",
                            flush=True,
                        )
                        fallback_warned = True
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    eff_bs = 1
                    pos = 0
                else:
                    raise

            # 若 eff_bs < 7 或首轮触发回退，按 eff_bs 继续执行剩余变体
            variant_names = frame_state["variant_names"]
            variant_masks = frame_state["variant_masks"]
            variant_metas = frame_state["variant_metas"]
            h, w = frame_state["h"], frame_state["w"]
            nb_h, nb_w = frame_state["nb_h"], frame_state["nb_w"]
            num_agents = frame_state["num_agents"]
            agent_mask = frame_state["agent_mask"]
            base_keep = frame_state["base_keep"]

            while pos < len(variant_masks):
                chunk_n = min(eff_bs, len(variant_masks) - pos)
                chunk_names = variant_names[pos : pos + chunk_n]
                chunk_masks = torch.stack(variant_masks[pos : pos + chunk_n], dim=0)
                keep_px = expand_block_mask(chunk_masks, h, w, args.block_size)
                try:
                    injector.set_keep(keep_px)
                    out_batch = model(batch["ego"])
                    injector.clear()
                    for j, v_name in enumerate(chunk_names):
                        out_single = slice_model_output(out_batch, j, chunk_n)
                        res = ds.post_process(batch, {"ego": out_single})
                        variant_recs[v_name] = record_single_real(eval_utils, res)
                    pos += chunk_n
                except RuntimeError as exc:
                    injector.clear()
                    if chunk_n > 1:
                        if not fallback_warned:
                            print(
                                f"[qmap][警告] 批量前向 (M={chunk_n}) 触发 RuntimeError "
                                f"({str(exc)[:100]})，自动降级为 batch_size=1（仍复用已加载帧且基线仅跑一次）。",
                                flush=True,
                            )
                            fallback_warned = True
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        eff_bs = 1
                        continue
                    raise

            num_active_remote = (
                int((agent_mask.reshape(-1)[1:] > 0).sum().item())
                if agent_mask is not None
                else int(max(0, num_agents - 1))
            )
            inter_recs = {
                name: {"meta": variant_metas[name], **variant_recs[name]}
                for name in INTERVENTION_NAMES
            }

            per_frame_records.append(
                {
                    "step": int(step),
                    "dataset_idx": int(ds_idx),
                    "grid_shape": [int(nb_h), int(nb_w)],
                    "num_agents": int(num_agents),
                    "num_active_remote": num_active_remote,
                    "baseline_kept_blocks": int(base_keep.sum().item()),
                    "baseline_total_blocks": int(base_keep.numel()),
                    "baseline_keep_ratio": round(
                        float(base_keep.sum().item()) / max(1, int(base_keep.numel())), 4
                    ),
                    "base": variant_recs["base"],
                    "interventions": inter_recs,
                }
            )

            el = time.time() - t0
            print(
                f"[qmap] 帧 {step + 1}/{n} (idx={ds_idx})  累计 {el:.1f}s "
                f"({el / (step + 1):.2f}s/帧, eff_bs={eff_bs})",
                flush=True,
            )

    elapsed_s = time.time() - t0
    return {
        "schema_version": "pijwm_qmap_intervene_v1",
        "mode": "real",
        "config": {
            "cfg": args.cfg,
            "ckpt": args.ckpt,
            "ratio": float(args.ratio),
            "block_size": int(args.block_size),
            "seed": int(args.seed),
            "frames_requested": int(args.frames),
            "stride_requested": int(args.stride),
            "effective_stride": int(eff_stride),
            "batch_size": int(args.batch_size),
            "effective_batch_size": int(eff_bs),
            "total_dataset_frames": int(total_n),
            "selected_indices": [int(i) for i in idxs],
            "interventions": list(INTERVENTION_NAMES),
            "thresholds": list(THRESHOLDS),
            "sender_only_selection_guarantee": True,
        },
        "elapsed_s": round(elapsed_s, 2),
        "frames": len(per_frame_records),
        "per_frame": per_frame_records,
    }


# ============================================================================
# 8. CLI 入口
# ============================================================================

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="PIJWM 2.1.8 质量映射配对干预实验脚本（支持真实 V2XViT 与合成自检模式）"
    )
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml", help="模型配置 yaml 路径")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth", help="冻结模型权重路径")
    ap.add_argument("--code-dir", default="/root/code", help="云端 OpenCOOD 代码目录")
    ap.add_argument("--root", default="/mnt/data/airv2x/train", help="训练集目录")
    ap.add_argument("--val", default="/mnt/data/airv2x/val", help="验证集目录")
    ap.add_argument("--ratio", type=float, default=0.3, help="l2 基线远端保留比例（默认 0.3）")
    ap.add_argument("--block-size", type=int, default=BLOCK_DEFAULT, help="特征块边长（默认 12 格 = 9.6 m）")
    ap.add_argument("--frames", type=int, default=12, help="抽样帧数（默认 12 帧试点；0 表示全量）")
    ap.add_argument(
        "--stride",
        type=int,
        default=0,
        help="抽帧步长（>0 按指定步长等间隔抽样；0 时自动按 total//frames 等间隔抽样，绝不取前 N 帧）",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=7,
        help="同帧变体批量大小（默认 7 = 1 基线 + 6 干预，一次拼 batch 跑；OOM 或不兼容时自动降级）",
    )
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 预取 worker 数")
    ap.add_argument("--seed", type=int, default=0, help="显式随机种子（保证同种子完全可复现）")
    ap.add_argument("--out", required=True, help="逐帧干预结果落盘 JSON 路径")

    # 合成数据端到端自检参数
    ap.add_argument("--synthetic", action="store_true", help="启用合成数据模式（本地端到端自检）")
    ap.add_argument("--synth-frames", type=int, default=3, help="合成模式总帧数（默认 3）")
    ap.add_argument("--synth-gt", type=int, default=10, help="合成模式每帧 GT 框数（默认 10）")
    ap.add_argument("--synth-agents", type=int, default=4, help="合成模式智能体数（1 ego + 3 远端）")
    ap.add_argument("--synth-grid", default="3x4", help="合成模式块网格 nb_h x nb_w（如 3x4 或 1x5）")
    ap.add_argument("--synth-block-size", type=int, default=2, help="合成模式单块特征边长（默认 2）")
    ap.add_argument("--synth-empty-gt", action="store_true", help="合成模式将末帧设为 0 GT 以测试空数据边界")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.synthetic:
        payload = run_synthetic_mode(args)
    else:
        payload = run_real_mode(args)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(
        f"[qmap] 完成（mode={payload['mode']}, frames={payload['frames']}, "
        f"elapsed={payload['elapsed_s']}s）-> 已落盘 {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1.8：质量映射干预实验分析脚本。

输入：`intervene.py` 落盘的逐帧干预 JSON（含 base 与 6 种干预的逐帧 TP/FP/score/GT）。
输出：
  1. 数据集级 AP（@0.3 / @0.5 / @0.7）与相对基线的 ΔAP，附连续帧分块 bootstrap 95% CI
     （默认连续 25 帧一块、1000 次重采样；样本不足时显式告警并自适应降级块长以完成流程计算）
  2. 逐帧增量异质性：ΔTP、ΔFP、ΔTP - ΔFP、Δmean_score（严禁把逐帧 AP 平均当主结果）
  3. 成本归一化效用表：
       - 删除（del_high / del_low）：ΔAP 每块（同时给出保留该块的边际价值 = -ΔAP / 块）
       - 添加（add_rand / add_lowq）：ΔAP 每块
       - 换块（swap）：ΔAP 每预算（同预算 Δbudget = 0）
       - 组块（group2x2）：ΔAP 每 k 块（按实际删掉的已选块数 k 归一化，并同步报每组 ΔAP）
  4. 按干预类型、按能量分位（low / mid / high）分组的配对效用汇总
     （分位子集均与同一批帧的基线配对比较，不跨帧集混比）。

官方 AP 口径说明（严禁擅改）：
  与 `opencood/utils/eval_utils.calculate_ap(global_sort_detections=False)` 逐位一致：
  每帧内部按检测分数降序排列，跨帧**按帧顺序首尾拼接**后直接累加计算 VOC 2010 AP，
  不做跨帧全局重排（同一份数据全局重排与官方口径可差 3+ 分）。

用法示例：
  python analyze.py synth_intervene.json --out synth_summary.json
  python analyze.py /root/ckpt/qmap_pilot_12f.json --block 25 --n-boot 1000 --seed 0 --out summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THRESHOLDS = ("0.3", "0.5", "0.7")
STRATA_ORDER = ("low", "mid", "high")


# ============================================================================
# 1. 官方同口径数据集级 AP（逐帧降序 + 按帧顺序拼接累加 + VOC 2010 单调包络）
# ============================================================================

def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """复刻 opencood/utils/eval_utils.voc_ap（VOC 2010 单调包络面积）。"""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def dataset_ap(frame_dicts: Sequence[Dict[str, Any]], th: str) -> float:
    """按官方口径计算数据集级 AP（百分制 0..100）。

    注意：不跨帧全局排序，直接按帧顺序拼接每帧内已按分数降序排好的 tp/fp 列表。
    空 GT 返回 NaN；有 GT 但零预测返回 0.0。
    """
    tps: List[int] = []
    fps: List[int] = []
    gt_total = 0
    for rec in frame_dicts:
        d = rec[th]
        tps.extend(d["tp"])
        fps.extend(d["fp"])
        gt_total += int(d["gt"])
    if gt_total == 0:
        return float("nan")
    if not tps:
        return 0.0
    tp_c = np.cumsum(np.asarray(tps, dtype=np.float64))
    fp_c = np.cumsum(np.asarray(fps, dtype=np.float64))
    rec_arr = tp_c / float(gt_total)
    prec_arr = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    return voc_ap(rec_arr, prec_arr) * 100.0


def aggregate_counts(frame_dicts: Sequence[Dict[str, Any]], th: str) -> Dict[str, Any]:
    """汇总数据集级 TP / FP / GT / Recall / Precision / 框每帧。"""
    tp = sum(int(sum(r[th]["tp"])) for r in frame_dicts)
    fp = sum(int(sum(r[th]["fp"])) for r in frame_dicts)
    gt = sum(int(r[th]["gt"]) for r in frame_dicts)
    n = len(frame_dicts)
    return {
        "frames": n,
        "tp": tp,
        "fp": fp,
        "gt": gt,
        "boxes_per_frame": round((tp + fp) / n, 3) if n > 0 else float("nan"),
        "recall_pct": round(tp / gt * 100.0, 2) if gt > 0 else float("nan"),
        "precision_pct": round(tp / (tp + fp) * 100.0, 2) if (tp + fp) > 0 else float("nan"),
    }


# ============================================================================
# 2. 连续帧分块配对 Bootstrap（保时间相关性 + 同批帧严格配对）
# ============================================================================

def paired_block_bootstrap(
    base_records: Sequence[Dict[str, Any]],
    int_records: Sequence[Dict[str, Any]],
    th: str,
    block_size: int,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """对 (int_records - base_records) 的数据集级 ΔAP 做连续帧分块配对 bootstrap。"""
    n = len(base_records)
    assert len(int_records) == n, "基线与干预帧数不一致"

    ap_base = dataset_ap(base_records, th)
    ap_int = dataset_ap(int_records, th)
    delta = ap_int - ap_base if (not math.isnan(ap_base) and not math.isnan(ap_int)) else float("nan")

    if n == 0:
        return {
            "ap_base": float("nan"),
            "ap_int": float("nan"),
            "delta_ap": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "eff_block": 0,
            "num_blocks": 0,
            "degraded": True,
            "valid_boots": 0,
            "significant": False,
        }

    # 连续块长度检查：若样本帧数不足以形成至少 2 个完整块，显式标记 degraded 并自适应缩块
    req_block = max(1, int(block_size))
    degraded = False
    if n >= 2 * req_block:
        eff_block = req_block
    else:
        degraded = True
        eff_block = max(1, min(req_block, n // 3 if n >= 3 else 1))

    nb = n // eff_block
    blocks = [list(range(i * eff_block, (i + 1) * eff_block)) for i in range(nb)]
    dropped_tail = n - nb * eff_block

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        pick = rng.integers(0, nb, size=nb)
        sample_idx = [i for bi in pick for i in blocks[int(bi)]]
        a_int = dataset_ap([int_records[i] for i in sample_idx], th)
        a_base = dataset_ap([base_records[i] for i in sample_idx], th)
        diffs[b_idx] = a_int - a_base

    valid = diffs[~np.isnan(diffs)]
    if valid.size == 0:
        lo, hi = float("nan"), float("nan")
        sig = False
    else:
        lo, hi = (float(v) for v in np.percentile(valid, [2.5, 97.5]))
        sig = (not degraded) and (lo > 0.0 or hi < 0.0)

    return {
        "ap_base": round(ap_base, 4) if not math.isnan(ap_base) else float("nan"),
        "ap_int": round(ap_int, 4) if not math.isnan(ap_int) else float("nan"),
        "delta_ap": round(delta, 4) if not math.isnan(delta) else float("nan"),
        "ci_lo": round(lo, 4) if not math.isnan(lo) else float("nan"),
        "ci_hi": round(hi, 4) if not math.isnan(hi) else float("nan"),
        "eff_block": int(eff_block),
        "num_blocks": int(nb),
        "dropped_tail_frames": int(dropped_tail),
        "degraded": bool(degraded),
        "valid_boots": int(valid.size),
        "significant": bool(sig),
    }


# ============================================================================
# 3. 逐帧增量异质性分析（ΔTP、ΔFP、ΔTP - ΔFP、Δmean_score）
# ============================================================================

def per_frame_heterogeneity(
    base_records: Sequence[Dict[str, Any]],
    int_records: Sequence[Dict[str, Any]],
    th: str,
) -> Dict[str, Any]:
    """计算逐帧 ΔTP、ΔFP、ΔTP - ΔFP 与均值置信度偏移（不计算逐帧 AP 平均）。"""
    d_tp: List[int] = []
    d_fp: List[int] = []
    d_net: List[int] = []
    d_score: List[float] = []

    for b_rec, i_rec in zip(base_records, int_records):
        b_d = b_rec[th]
        i_d = i_rec[th]
        dt = int(sum(i_d["tp"])) - int(sum(b_d["tp"]))
        df = int(sum(i_d["fp"])) - int(sum(b_d["fp"]))
        d_tp.append(dt)
        d_fp.append(df)
        d_net.append(dt - df)

        b_sc = b_d.get("score") or []
        i_sc = i_d.get("score") or []
        if b_sc and i_sc:
            d_score.append(float(np.mean(i_sc)) - float(np.mean(b_sc)))

    def _dist(vals: Sequence[float]) -> Dict[str, float]:
        if not vals:
            return {"mean": float("nan"), "median": float("nan"), "std": float("nan"),
                    "min": float("nan"), "max": float("nan")}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(arr.std(ddof=0)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    n = len(d_net)
    n_pos = sum(1 for v in d_net if v > 0)
    n_zero = sum(1 for v in d_net if v == 0)
    n_neg = sum(1 for v in d_net if v < 0)

    return {
        "frames": n,
        "sum_d_tp": int(sum(d_tp)),
        "sum_d_fp": int(sum(d_fp)),
        "sum_d_tp_minus_fp": int(sum(d_net)),
        "d_tp": _dist(d_tp),
        "d_fp": _dist(d_fp),
        "d_tp_minus_fp": _dist(d_net),
        "d_mean_score": _dist(d_score),
        "net_pos_frames": n_pos,
        "net_zero_frames": n_zero,
        "net_neg_frames": n_neg,
    }


# ============================================================================
# 4. 成本归一化效用与能量分位分组汇总
# ============================================================================

def cost_normalized_utility(
    name: str,
    delta_ap_by_th: Dict[str, float],
    metas: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """按干预类型计算成本归一化效用：
      - del_high / del_low : ΔAP / block（以及保留 1 块的边际贡献 = -ΔAP / block）
      - add_rand / add_lowq: ΔAP / block
      - swap               : ΔAP / budget（同预算换块，分母 = 1 次换块）
      - group2x2           : ΔAP / k_blocks（按实际删除已选块数均值 k 归一化）
    """
    ks = [int(m.get("k_effective", 0)) for m in metas]
    mean_k = float(np.mean(ks)) if ks else 0.0
    cost_unit = metas[0].get("cost_unit", "per_block") if metas else "per_block"

    if name == "swap" or cost_unit == "per_budget":
        denom = 1.0
        unit_label = "ΔAP / 同预算换块"
    elif name == "group2x2" or cost_unit == "per_k_blocks":
        denom = mean_k if mean_k > 0 else float("nan")
        unit_label = f"ΔAP / k块 (均值k={mean_k:.2f})"
    else:
        denom = mean_k if mean_k > 0 else 1.0
        unit_label = "ΔAP / 块"

    norm_vals: Dict[str, float] = {}
    keep_value: Dict[str, float] = {}
    for th in THRESHOLDS:
        d = delta_ap_by_th[th]
        if math.isnan(d) or math.isnan(denom) or denom == 0.0:
            norm_vals[th] = float("nan")
            keep_value[th] = float("nan")
        else:
            v = d / denom
            norm_vals[th] = round(v, 4)
            # 对删除类干预，删 1 块导致 AP 变化 ΔAP => 保留该块的边际价值为 -ΔAP/块
            keep_value[th] = round(-v if name.startswith("del") or name == "group2x2" else v, 4)

    return {
        "intervention": name,
        "cost_unit": cost_unit,
        "unit_label": unit_label,
        "mean_k_effective": round(mean_k, 3),
        "raw_delta_ap": {th: round(delta_ap_by_th[th], 4) if not math.isnan(delta_ap_by_th[th]) else float("nan")
                         for th in THRESHOLDS},
        "normalized_delta_ap": norm_vals,
        "marginal_keep_or_add_value": keep_value,
    }


def grouped_by_stratum(
    per_frame: Sequence[Dict[str, Any]],
    intervention_names: Sequence[str],
    th: str = "0.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按 (干预类型, 能量分位) 与 (操作大类, 能量分位) 分组计算配对效用。

    严格配对原则：子集内的 ΔAP 始终对比同一批帧的基线 AP，不与全量基线混比。
    """
    by_type_stratum: List[Dict[str, Any]] = []
    pooled_buckets: Dict[Tuple[str, str], Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    for name in intervention_names:
        if name.startswith("del"):
            op_family = "delete_single"
        elif name == "group2x2":
            op_family = "delete_group2x2"
        elif name.startswith("add"):
            op_family = "add_single"
        else:
            op_family = "swap_same_budget"

        for strat in STRATA_ORDER:
            sub_base: List[Dict[str, Any]] = []
            sub_int: List[Dict[str, Any]] = []
            sub_meta: List[Dict[str, Any]] = []
            for fr in per_frame:
                irec = fr["interventions"].get(name)
                if irec is None:
                    continue
                meta = irec.get("meta", {})
                if meta.get("energy_stratum") == strat:
                    sub_base.append(fr["base"])
                    sub_int.append(irec)
                    sub_meta.append(meta)

            if not sub_base:
                continue

            ap_b = dataset_ap(sub_base, th)
            ap_i = dataset_ap(sub_int, th)
            d_ap = ap_i - ap_b if (not math.isnan(ap_b) and not math.isnan(ap_i)) else float("nan")
            mean_k = float(np.mean([int(m.get("k_effective", 1)) for m in sub_meta]))
            denom = 1.0 if name == "swap" else (mean_k if mean_k > 0 else float("nan"))
            norm_u = d_ap / denom if (not math.isnan(d_ap) and not math.isnan(denom) and denom > 0) else float("nan")
            het = per_frame_heterogeneity(sub_base, sub_int, th)
            mean_e = float(np.mean([float(m.get("target_energy", 0.0)) for m in sub_meta]))

            by_type_stratum.append(
                {
                    "intervention": name,
                    "op_family": op_family,
                    "energy_stratum": strat,
                    "frames": len(sub_base),
                    "mean_target_energy": round(mean_e, 5),
                    "mean_k_effective": round(mean_k, 3),
                    "ap_base_matched": round(ap_b, 4) if not math.isnan(ap_b) else float("nan"),
                    "ap_int_matched": round(ap_i, 4) if not math.isnan(ap_i) else float("nan"),
                    "delta_ap": round(d_ap, 4) if not math.isnan(d_ap) else float("nan"),
                    "norm_delta_ap": round(norm_u, 4) if not math.isnan(norm_u) else float("nan"),
                    "mean_d_tp": het["d_tp"]["mean"],
                    "mean_d_fp": het["d_fp"]["mean"],
                    "mean_d_net": het["d_tp_minus_fp"]["mean"],
                }
            )

            key = (op_family, strat)
            if key not in pooled_buckets:
                pooled_buckets[key] = ([], [], [])
            pooled_buckets[key][0].extend(sub_base)
            pooled_buckets[key][1].extend(sub_int)
            pooled_buckets[key][2].extend(sub_meta)

    pooled_rows: List[Dict[str, Any]] = []
    for op_family in ("delete_single", "delete_group2x2", "add_single", "swap_same_budget"):
        for strat in STRATA_ORDER:
            key = (op_family, strat)
            if key not in pooled_buckets:
                continue
            sb, si, sm = pooled_buckets[key]
            ap_b = dataset_ap(sb, th)
            ap_i = dataset_ap(si, th)
            d_ap = ap_i - ap_b if (not math.isnan(ap_b) and not math.isnan(ap_i)) else float("nan")
            mean_k = float(np.mean([int(m.get("k_effective", 1)) for m in sm]))
            denom = 1.0 if op_family == "swap_same_budget" else (mean_k if mean_k > 0 else float("nan"))
            norm_u = d_ap / denom if (not math.isnan(d_ap) and not math.isnan(denom) and denom > 0) else float("nan")
            het = per_frame_heterogeneity(sb, si, th)
            mean_e = float(np.mean([float(m.get("target_energy", 0.0)) for m in sm]))
            pooled_rows.append(
                {
                    "op_family": op_family,
                    "energy_stratum": strat,
                    "samples": len(sb),
                    "mean_target_energy": round(mean_e, 5),
                    "mean_k_effective": round(mean_k, 3),
                    "ap_base_matched": round(ap_b, 4) if not math.isnan(ap_b) else float("nan"),
                    "ap_int_matched": round(ap_i, 4) if not math.isnan(ap_i) else float("nan"),
                    "delta_ap": round(d_ap, 4) if not math.isnan(d_ap) else float("nan"),
                    "norm_delta_ap": round(norm_u, 4) if not math.isnan(norm_u) else float("nan"),
                    "mean_d_tp": het["d_tp"]["mean"],
                    "mean_d_fp": het["d_fp"]["mean"],
                    "mean_d_net": het["d_tp_minus_fp"]["mean"],
                }
            )
    return by_type_stratum, pooled_rows


# ============================================================================
# 5. 格式化输出与主流程
# ============================================================================

def _fmt(v: float, signed: bool = False, width: int = 7) -> str:
    if isinstance(v, float) and math.isnan(v):
        return f"{'NaN':>{width}}"
    return f"{v:+{width}.2f}" if signed else f"{v:{width}.2f}"


def analyze_payload(
    data: Dict[str, Any],
    block_size: int = 25,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """核心分析入口，返回完整结构化汇总字典。"""
    per_frame = data["per_frame"]
    n_frames = len(per_frame)
    cfg = data.get("config", {})
    intervention_names = list(cfg.get("interventions", []))
    if not intervention_names and per_frame:
        intervention_names = list(per_frame[0].get("interventions", {}).keys())

    base_records = [fr["base"] for fr in per_frame]
    baseline_summary = {
        th: {
            "ap": round(dataset_ap(base_records, th), 4)
            if not math.isnan(dataset_ap(base_records, th))
            else float("nan"),
            **aggregate_counts(base_records, th),
        }
        for th in THRESHOLDS
    }

    bootstrap_results: Dict[str, Dict[str, Any]] = {}
    heterogeneity_results: Dict[str, Dict[str, Any]] = {}
    cost_table: List[Dict[str, Any]] = []

    for idx_i, name in enumerate(intervention_names):
        int_records = [fr["interventions"][name] for fr in per_frame]
        metas = [fr["interventions"][name].get("meta", {}) for fr in per_frame]

        bootstrap_results[name] = {}
        heterogeneity_results[name] = {}
        delta_map: Dict[str, float] = {}
        for idx_t, th in enumerate(THRESHOLDS):
            # 显式派生确定性种子，确保不同干预/阈值独立且完全可复现
            b_seed = (seed * 1000003 + idx_i * 1009 + idx_t * 37) & 0xFFFFFFFF
            b_res = paired_block_bootstrap(
                base_records, int_records, th, block_size=block_size, n_boot=n_boot, seed=b_seed
            )
            bootstrap_results[name][th] = b_res
            delta_map[th] = b_res["delta_ap"]
            heterogeneity_results[name][th] = per_frame_heterogeneity(base_records, int_records, th)

        cost_table.append(cost_normalized_utility(name, delta_map, metas))

    by_type_stratum, pooled_stratum = grouped_by_stratum(per_frame, intervention_names, th="0.5")

    any_degraded = any(
        bootstrap_results[name]["0.5"]["degraded"]
        for name in intervention_names
    ) if intervention_names else True
    eff_block_used = (
        bootstrap_results[intervention_names[0]]["0.5"]["eff_block"]
        if intervention_names
        else 0
    )

    return {
        "schema_version": "pijwm_qmap_analysis_v1",
        "source_mode": data.get("mode", "unknown"),
        "frames": n_frames,
        "selected_indices": cfg.get("selected_indices", []),
        "sender_only_selection_guarantee": bool(cfg.get("sender_only_selection_guarantee", False)),
        "bootstrap_config": {
            "requested_block": int(block_size),
            "effective_block": int(eff_block_used),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "degraded": bool(any_degraded),
        },
        "baseline": baseline_summary,
        "dataset_ap_and_ci": bootstrap_results,
        "per_frame_heterogeneity": heterogeneity_results,
        "cost_normalized_utility": cost_table,
        "grouped_by_type_and_stratum_iou50": by_type_stratum,
        "pooled_by_family_and_stratum_iou50": pooled_stratum,
    }


def print_report(summary: Dict[str, Any]) -> None:
    """以可读表格打印四项核心输出。"""
    bc = summary["bootstrap_config"]
    print("=" * 88)
    print(
        f"PIJWM 2.1.8 质量映射干预分析  |  模式={summary['source_mode']}  |  "
        f"帧数={summary['frames']}  |  仅发送端选块={summary['sender_only_selection_guarantee']}"
    )
    print(
        f"口径：数据集级官方 AP（逐帧降序 + 按帧顺序拼接，非全局排序，非逐帧 AP 平均）"
    )
    if bc["degraded"]:
        print(
            f"[提示] 样本帧数 {summary['frames']} < 2×请求块长 {bc['requested_block']}，"
            f"分块 bootstrap 自动降级为有效块长 {bc['effective_block']}（{bc['n_boot']} 次）；"
            f"当前 CI 仅用于流程验收，正式显著性结论需扩大帧数（建议 ≥60~100 帧）。"
        )
    else:
        print(
            f"分块 bootstrap：连续 {bc['effective_block']} 帧一块，{bc['n_boot']} 次重采样，seed={bc['seed']}"
        )
    print("=" * 88)

    # 基线摘要
    print("\n【基线（l2:0.3，单帧仅运行一次）】")
    for th in THRESHOLDS:
        b = summary["baseline"][th]
        print(
            f"  IoU@{th}: AP = {_fmt(b['ap'])}  |  "
            f"TP={b['tp']:>4}  FP={b['fp']:>4}  GT={b['gt']:>4}  "
            f"Recall={_fmt(b['recall_pct'], width=6)}%  Prec={_fmt(b['precision_pct'], width=6)}%  "
            f"框/帧={b['boxes_per_frame']:.2f}"
        )

    # 表 1：数据集级 AP 与分块 bootstrap 95% CI
    print("\n【1. 数据集级 AP 与相对基线 ΔAP（附连续帧分块 Bootstrap 95% CI）】")
    for th in THRESHOLDS:
        print(f"  --- IoU@{th} ---")
        print(f"  {'干预':<12}{'AP_base':>9}{'AP_int':>9}{'ΔAP':>9}  {'95% CI':<19}{'判定'}")
        for name, res_by_th in summary["dataset_ap_and_ci"].items():
            r = res_by_th[th]
            ci_str = f"[{_fmt(r['ci_lo'], signed=True, width=6)}, {_fmt(r['ci_hi'], signed=True, width=6)}]"
            if r["degraded"]:
                tag = "样本不足(仅流程参考)"
            elif r["significant"]:
                tag = "显著"
            else:
                tag = "不显著(跨0)"
            print(
                f"  {name:<12}{_fmt(r['ap_base'], width=9)}{_fmt(r['ap_int'], width=9)}"
                f"{_fmt(r['delta_ap'], signed=True, width=9)}  {ci_str:<19}{tag}"
            )

    # 表 2：逐帧增量异质性（IoU@0.5）
    print("\n【2. 逐帧增量异质性（IoU@0.5；仅用于异质性诊断，不作主 AP 口径）】")
    print(
        f"  {'干预':<12}{'ΣΔTP':>6}{'ΣΔFP':>6}{'Σ(TP-FP)':>9}"
        f"{'均值ΔTP':>9}{'均值ΔFP':>9}{'均值净增':>9}{'标准差':>8}{'正/零/负帧':>12}{'均值Δscore':>11}"
    )
    for name, het_by_th in summary["per_frame_heterogeneity"].items():
        h = het_by_th["0.5"]
        pzn = f"{h['net_pos_frames']}/{h['net_zero_frames']}/{h['net_neg_frames']}"
        print(
            f"  {name:<12}{h['sum_d_tp']:>+6d}{h['sum_d_fp']:>+6d}{h['sum_d_tp_minus_fp']:>+9d}"
            f"{_fmt(h['d_tp']['mean'], signed=True, width=9)}"
            f"{_fmt(h['d_fp']['mean'], signed=True, width=9)}"
            f"{_fmt(h['d_tp_minus_fp']['mean'], signed=True, width=9)}"
            f"{_fmt(h['d_tp_minus_fp']['std'], width=8)}"
            f"{pzn:>12}"
            f"{_fmt(h['d_mean_score']['mean'], signed=True, width=11)}"
        )

    # 表 3：成本归一化效用表
    print("\n【3. 成本归一化效用表（删除/添加=ΔAP每块；swap=ΔAP每预算；group2x2=ΔAP每k块）】")
    print(
        f"  {'干预':<12}{'归一化口径':<26}{'均值k':>7}"
        f"{'归一化@0.3':>11}{'归一化@0.5':>11}{'归一化@0.7':>11}{'保留/增效@0.5':>14}"
    )
    for row in summary["cost_normalized_utility"]:
        n_ap = row["normalized_delta_ap"]
        kv = row["marginal_keep_or_add_value"]
        print(
            f"  {row['intervention']:<12}{row['unit_label']:<26}{row['mean_k_effective']:>7.2f}"
            f"{_fmt(n_ap['0.3'], signed=True, width=11)}"
            f"{_fmt(n_ap['0.5'], signed=True, width=11)}"
            f"{_fmt(n_ap['0.7'], signed=True, width=11)}"
            f"{_fmt(kv['0.5'], signed=True, width=14)}"
        )

    # 表 4A：按干预类型 × 能量分位分组（IoU@0.5，同帧配对基线）
    print("\n【4A. 按干预类型 × 能量分位分组汇总（IoU@0.5，同子集帧配对基线）】")
    print(
        f"  {'干预':<12}{'分位':<6}{'帧数':>5}{'均值能量':>10}{'均值k':>6}"
        f"{'配对基线':>9}{'干预AP':>9}{'ΔAP':>8}{'归一化ΔAP':>10}{'均值净Δ':>9}"
    )
    for row in summary["grouped_by_type_and_stratum_iou50"]:
        print(
            f"  {row['intervention']:<12}{row['energy_stratum']:<6}{row['frames']:>5d}"
            f"{row['mean_target_energy']:>10.4f}{row['mean_k_effective']:>6.2f}"
            f"{_fmt(row['ap_base_matched'], width=9)}{_fmt(row['ap_int_matched'], width=9)}"
            f"{_fmt(row['delta_ap'], signed=True, width=8)}"
            f"{_fmt(row['norm_delta_ap'], signed=True, width=10)}"
            f"{_fmt(row['mean_d_net'], signed=True, width=9)}"
        )

    # 表 4B：按操作大类 × 能量分位汇总
    print("\n【4B. 按操作大类 × 能量分位汇总（IoU@0.5，不混池正负操作）】")
    print(
        f"  {'操作大类':<18}{'分位':<6}{'样本':>5}{'均值能量':>10}"
        f"{'配对基线':>9}{'干预AP':>9}{'ΔAP':>8}{'归一化ΔAP':>10}{'均值净Δ':>9}"
    )
    for row in summary["pooled_by_family_and_stratum_iou50"]:
        print(
            f"  {row['op_family']:<18}{row['energy_stratum']:<6}{row['samples']:>5d}"
            f"{row['mean_target_energy']:>10.4f}"
            f"{_fmt(row['ap_base_matched'], width=9)}{_fmt(row['ap_int_matched'], width=9)}"
            f"{_fmt(row['delta_ap'], signed=True, width=8)}"
            f"{_fmt(row['norm_delta_ap'], signed=True, width=10)}"
            f"{_fmt(row['mean_d_net'], signed=True, width=9)}"
        )


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PIJWM 2.1.8 质量映射干预实验分析脚本")
    ap.add_argument("input_json", help="intervene.py 输出的逐帧干预 JSON 路径")
    ap.add_argument("--block", type=int, default=25, help="分块 bootstrap 连续帧块长（默认 25）")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap 重采样次数（默认 1000）")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap 显式随机种子（默认 0）")
    ap.add_argument("--out", default="", help="可选：将结构化汇总结果另存为 JSON")
    return ap


def _sanitize_json(obj: Any) -> Any:
    """将 NaN/Inf 转为 None 以符合严格 JSON 规范。"""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def main() -> None:
    args = build_argparser().parse_args()
    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = analyze_payload(
        data,
        block_size=args.block,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print_report(summary)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(_sanitize_json(summary), f, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"\n[qmap] 汇总结果已写入 {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.0.2-Y1.3-B 口径对齐：样本对账 + 修参考集 bug + 公平参照。

背景（预注册 3.0.2 已锁判据 C-1~C-4）：
  问题一：被筛掉的 2,412 条是帧 40–139 整段被排除（帧级上下文只算了 140–239）
  问题二：frame_context_probe.py 只筛 layer=="40k" 没筛 kind=="greedy"，
          同帧反复赋值后覆盖，导致 5 个候选统计量语义错误

本脚本只做三件事，不训练任何新模型：
  1) 样本对账（C-1）
  2) 重算 200 帧的候选统计量（C-2/C-3），只读 s9_age_merged.json，不碰点云
  3) 原模型公平参照（C-4），结构与 y1_audit_setnet 完全一致

输出 results/s9v4/ref_audit.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
AGE = P / "results/s9v3/s9_age_merged.json"
OLD = P / "results/s9v2/m200v3_5layer.json"
NEW = P / "results/s9v4/s1b_labels.json"
CTX_OLD = P / "results/s9v3/frame_ctx.json"
OUT = P / "results/s9v4/ref_audit.json"
GRID = (5, 15)          # 空间网格
LAYER = "40k"
FAMILY = "greedy"


# ---------------- 1) 样本对账 ----------------
def audit_samples():
    print("=" * 72)
    print("一、样本对账（C-1）")
    print("=" * 72)
    ctx = json.load(open(CTX_OLD, encoding="utf-8"))["rows"]
    ctx_frames = {int(k) for k in ctx}

    rows_out = []
    tot = kept_all = 0
    frames_all = set()
    for src in (OLD, NEW):
        d = json.load(open(src, encoding="utf-8"))
        rows = d["rows"]
        frames = {int(r["frame"]) for r in rows}
        kept = sum(1 for r in rows if int(r["frame"]) in ctx_frames)
        dropped = len(rows) - kept
        dropped_frames = sorted(frames - ctx_frames)
        tot += len(rows)
        kept_all += kept
        frames_all |= frames
        rows_out.append({
            "file": src.name, "rows": len(rows), "frames": len(frames),
            "frame_min": min(frames), "frame_max": max(frames),
            "kept": kept, "dropped": dropped,
            "dropped_frames": len(dropped_frames),
            "dropped_frame_range": [min(dropped_frames), max(dropped_frames)] if dropped_frames else None,
        })
        print(f"{src.name}: {len(rows)} 条 / {len(frames)} 帧 "
              f"({min(frames)}–{max(frames)})")
        print(f"   保留 {kept}，筛掉 {dropped}"
              + (f"（帧 {min(dropped_frames)}–{max(dropped_frames)} 整段）" if dropped_frames else ""))

    print(f"\n合计：原始 {tot} 条 / {len(frames_all)} 帧 → 实际评估 {kept_all} 条")
    print(f"⚠️ 3,867 条对应帧段 = {min(f for f in frames_all if f in ctx_frames)}"
          f"–{max(f for f in frames_all if f in ctx_frames)}，不是全部 200 帧")
    return {"sources": rows_out, "total_rows": tot,
            "total_frames": len(frames_all), "evaluated_rows": kept_all}


# ---------------- 2) 重算候选统计量 ----------------
def recompute_candidates():
    print()
    print("=" * 72)
    print("二、重算候选统计量（C-2 / C-3）")
    print("=" * 72)
    d = json.load(open(AGE, encoding="utf-8"))
    z = d["zero_rows"]

    # 按 (frame, layer, kind) 归组，检测同键多行（C-3 防再犯）
    buckets = defaultdict(list)
    for r in z:
        buckets[(int(r["frame"]), str(r.get("layer")), str(r.get("kind")))].append(r)

    dup = {k: len(v) for k, v in buckets.items() if len(v) > 1}
    if dup:
        print(f"⚠️ 发现同键多行 {len(dup)} 组，取第一条（样例：{list(dup)[0]} → {list(dup.values())[0]} 行）")
    else:
        print("✅ 每个 (frame, layer, kind) 只有一行，不存在覆盖问题")

    out = {}
    miss = []
    for (fr, layer, kind), rows in buckets.items():
        if layer != LAYER or kind != FAMILY:
            continue
        r = rows[0]
        slots = r.get("slots") or []
        if not slots:
            miss.append(fr)
            continue
        energies = [float(s[4]) for s in slots]
        cells = {(int(s[2]), int(s[3])) for s in slots}
        srcs = {(str(s[0]), int(s[1])) for s in slots}
        out[int(fr)] = {
            "k_ref": len(slots),
            "bytes_ref": float(r.get("bytes") or 0),
            "energy_p95": float(sorted(energies)[min(len(energies) - 1,
                                                    int(0.95 * len(energies)))]),
            "energy_med": float(float(np.median(energies))),
            "n_src_cand": len(srcs),
            "n_cells": len(cells),
        }

    frames = sorted(out)
    print(f"\n重算完成：{len(out)} 帧（{min(frames)}–{max(frames)}），缺 {len(miss)} 帧")

    # C-2：第 140 帧必须与旧值不同（旧值取自 rand，7 块）
    old140 = json.load(open(CTX_OLD, encoding="utf-8"))["rows"].get("140", {})
    new140 = out.get(140, {})
    print(f"\nC-2 第 140 帧对照：")
    print(f"   旧（取自 rand）：k_ref={old140.get('k_ref')}, bytes_ref={old140.get('bytes_ref')}")
    print(f"   新（取自 greedy）：k_ref={new140.get('k_ref')}, bytes_ref={new140.get('bytes_ref')}")
    c2 = (new140.get("k_ref") == 12 and old140.get("k_ref") == 7)
    print(f"   判定：{'✅ 通过（7→12，与 greedy 一致）' if c2 else '❌ 未通过，需查'}")

    return {"frames": len(out), "rows": out, "duplicates": len(dup),
            "C2_pass": bool(c2),
            "old_140": old140, "new_140": new140}


# ---------------- 3) 原模型公平参照 ----------------
def fair_reference(ctx_frames):
    """在指定帧集上重跑原模型（结构与 y1_audit_setnet 完全一致）。"""
    import torch
    from y1_audit_setnet import oof_setnet
    from y1_setnet import load
    from y1_stratified_audit import blocked_folds
    from scipy.stats import spearmanr

    print()
    print("=" * 72)
    print("三、原模型公平参照（C-4，不判过不过）")
    print("=" * 72)

    torch.set_num_threads(2)
    rows = load()          # 仍受 load() 内部 CTX 过滤约束 → 只会是 140–239
    fr = np.array([r["frame"] for r in rows])
    print(f"load() 返回 {len(rows)} 条 / {len(np.unique(fr))} 帧"
          f"（{min(fr)}–{max(fr)}）")

    folds = blocked_folds(sorted(set(fr.tolist())))
    preds, Y = oof_setnet(rows, folds)
    ok = np.isfinite(preds[0])
    preds = [p[ok] for p in preds]
    Y = Y[ok]
    fr_ok = fr[ok]
    Pm = np.mean(np.stack(preds, 0), 0)

    mae = float(np.abs(Pm - Y).mean())
    mae_seeds = [float(np.abs(p - Y).mean()) for p in preds]

    # 帧内相关
    within = []
    for f in np.unique(fr_ok):
        m = fr_ok == f
        if m.sum() >= 5 and np.ptp(Pm[m]) > 0 and np.ptp(Y[m]) > 0:
            r = spearmanr(Pm[m], Y[m]).statistic
            if np.isfinite(r):
                within.append(float(r))

    # 跨帧相关（池化）
    cross = float(spearmanr(Pm, Y).statistic)

    # 各块数段
    ks = np.array([len(r["slots"]) for r in rows])[ok]
    bands = {}
    for lo, hi, name in [(0, 4, "k<=4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 999, "k>=20")]:
        m = (ks >= lo) & (ks <= hi)
        if m.sum() < 20:
            continue
        bm = float(np.abs(Pm[m] - Y[m]).mean())
        bw = []
        for f in np.unique(fr_ok[m]):
            mm = m & (fr_ok == f)
            if mm.sum() >= 5 and np.ptp(Pm[mm]) > 0 and np.ptp(Y[mm]) > 0:
                r = spearmanr(Pm[mm], Y[mm]).statistic
                if np.isfinite(r):
                    bw.append(float(r))
        bands[name] = {"n": int(m.sum()), "mae": round(bm, 4),
                       "within_spearman": round(float(np.mean(bw)), 4) if bw else None,
                       "pass_008": bool(bm <= 0.08)}

    print(f"\n全局：MAE {mae:.4f}（三种子 {[round(x,4) for x in mae_seeds]}）")
    print(f"      帧内 ρ {np.mean(within):.4f}   跨帧 ρ {cross:.4f}")
    print(f"\n各块数段：")
    for name, v in bands.items():
        flag = "✅" if v["pass_008"] else "❌"
        print(f"  {name:>7} n={v['n']:>5} MAE={v['mae']:.4f} ρ={v['within_spearman']} {flag}")

    return {"n": int(len(Y)), "frames": int(len(np.unique(fr_ok))),
            "frame_range": [int(min(fr_ok)), int(max(fr_ok))],
            "mae": round(mae, 4),
            "mae_per_seed": [round(x, 4) for x in mae_seeds],
            "within_spearman": round(float(np.mean(within)), 4),
            "cross_frame_spearman": round(cross, 4),
            "bands": bands}


def main() -> int:
    res = {}
    res["sample_audit"] = audit_samples()
    res["candidates"] = recompute_candidates()

    # C-4：用重算后的 200 帧上下文做公平参照
    # 注意：y1_setnet.load() 内部读的是旧 CTX 文件，这里先如实报它现在的口径，
    # 修 CTX 之后才能扩到 200 帧 —— 那属于下一步，本脚本不擅自改。
    res["fair_reference"] = fair_reference(None)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

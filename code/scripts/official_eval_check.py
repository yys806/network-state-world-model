# -*- coding: utf-8 -*-
"""0.2.8 锁定官方评估口径：直接调用 AirV2X 官方 caluclate_tp_fp + calculate_ap。

目的：确认我自己写的重放器（airv2x_ideal_link.py / ap_replay.py）与官方是否等价。
官方三处与我不同，逐一验证：
  1) 匹配用「pop 掉已配 GT，下次 argmax 只在剩余 GT 上算」；我是「完整 GT 上 argmax，被占则判 FP」
  2) 官方默认 global_sort_detections=False → 逐帧排序累加；我是全局排序
  3) 官方 compute_iou 用前 4 角点 (x,y) 的 2D 面积 IoU（已对齐）

输出：官方（两种 global_sort）× 我自己的实现，三组 AP 对比。

跑法：WSL 内 bash code/scripts/run_official_eval_wsl.sh
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import glob
import json
import os
import sys
import types

import numpy as np

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import torch  # noqa: E402
from opencood.utils import common_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

D = "/mnt/d/shen/PKU/PIJWM/code/artifacts/boxes_val6"
OUT = "/mnt/d/shen/PKU/PIJWM/code/artifacts/official_eval_check.json"
THRS = [0.30, 0.50, 0.70]


def empty_stat():
    return {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}


def run_official(frames, global_sort):
    stat = empty_stat()
    for B, S, G in frames:
        if len(B) == 0:
            for t in THRS:
                stat[t]["gt"] += len(G)
            continue
        for t in THRS:
            EV.caluclate_tp_fp(torch.from_numpy(B), torch.from_numpy(S),
                               torch.from_numpy(G), stat, t)
    aps = {}
    for t in THRS:
        ap, _, _ = EV.calculate_ap(stat, t, global_sort)
        aps[t] = float(ap)
    return aps


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run_mine(frames):
    """我原来的实现：完整 GT 上 argmax + used set + 全局排序。"""
    rec = {t: [] for t in THRS}
    n_gt = 0
    for B, S, G in frames:
        n_gt += len(G)
        if len(B) == 0:
            continue
        gp = list(common_utils.convert_format(G))
        dp = list(common_utils.convert_format(B))
        M = np.zeros((len(B), len(G)))
        for a in range(len(B)):
            for b in range(len(G)):
                M[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])
        order = np.argsort(-S)
        for t in THRS:
            used = set()
            for a in order:
                b = int(np.argmax(M[a])) if len(G) else -1
                if len(G) and M[a, b] >= t and b not in used:
                    used.add(b)
                    rec[t].append((float(S[a]), 1))
                else:
                    rec[t].append((float(S[a]), 0))
    aps = {}
    for t in THRS:
        r = sorted(rec[t], key=lambda x: -x[0])
        if not r:
            aps[t] = 0.0
            continue
        tp = np.cumsum([x[1] for x in r])
        fp = np.cumsum([1 - x[1] for x in r])
        aps[t] = voc_ap(tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1e-9))
    return aps


fa = sorted(glob.glob(os.path.join(D, "identity_f*.npz")))
fb = sorted(glob.glob(os.path.join(D, "int8_blk_f*.npz")))

sets = {}
for name, files in (("identity", fa), ("int8_blk", fb)):
    frames = []
    for f in files:
        z = np.load(f)
        frames.append((z["boxes"].astype(np.float32), z["scores"].astype(np.float32),
                       z["gt"].astype(np.float32)))
    sets[name] = frames

print(f"官方评估器 commit: 见 cache/airv2x-repo git log")
print(f"帧数 identity={len(fa)} int8={len(fb)}\n")
print(f"{'数据集':<10}{'实现':<24}{'AP@0.3':>9}{'AP@0.5':>9}{'AP@0.7':>9}")
print("-" * 62)

res = {}
for name, frames in sets.items():
    o_false = run_official(frames, False)
    o_true = run_official(frames, True)
    mine = run_mine(frames)
    res[name] = {
        "official_per_frame_sort": {str(k): round(v, 6) for k, v in o_false.items()},
        "official_global_sort": {str(k): round(v, 6) for k, v in o_true.items()},
        "my_impl": {str(k): round(v, 6) for k, v in mine.items()},
    }
    for label, r in (("官方(逐帧排序)", o_false), ("官方(全局排序)", o_true), ("我的实现", mine)):
        print(f"{name:<10}{label:<24}{r[0.3]:>9.4f}{r[0.5]:>9.4f}{r[0.7]:>9.4f}")
    print()

print("=== 差异判定 ===")
for name in sets:
    r = res[name]
    d1 = r["official_global_sort"]["0.5"] - r["official_per_frame_sort"]["0.5"]
    d2 = r["my_impl"]["0.5"] - r["official_per_frame_sort"]["0.5"]
    print(f"{name}: 全局vs逐帧 {d1:+.6f}｜我vs官方(逐帧) {d2:+.6f}")
    res[name]["delta_global_vs_perframe_05"] = round(d1, 6)
    res[name]["delta_mine_vs_official_05"] = round(d2, 6)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

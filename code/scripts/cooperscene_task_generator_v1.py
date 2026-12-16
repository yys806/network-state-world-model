# -*- coding: utf-8 -*-
"""
CooperScene 任务生成器 v1 —— 按《PIJWM-任务定义与真值口径-20261117》实现

输出每个 (格子, 帧) 的任务及其实例化结果，供后续调度实验使用。

用法：
  python task_generator_v1.py --scene 1 --p0 0.2 --seed 42
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import yaml

DATA = str(_repo / "dataset/cooperscene/extracted")
OUT = str(_repo / "code/artifacts/legacy/tasks")

GRID = 10.0          # 格边长（米），冻结
XMIN, YMIN = -75.7, -109.4   # 场景 1 网格原点（实测目标位置最小值）
N_X, N_Y = 21, 20            # 实测得到


def load_frames(scene):
    root = os.path.join(DATA, scene)
    frames = sorted(int(os.path.basename(p).split(".")[0])
                    for p in glob.glob(os.path.join(root, "0", "*.pcd")))
    return root, frames


def frame_targets(root, frame):
    """返回该帧的并集目标：{id: {'loc':[x,y,z], 'extent':[..], 'angle':[..], 'srcs':[..]}}"""
    out = {}
    for a in "0123":
        p = os.path.join(root, a, f"{frame}.yaml")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        for tid, v in (y.get("vehicles") or {}).items():
            if tid in out:
                out[tid]["srcs"].append(a)
            else:
                out[tid] = {
                    "loc": v["location"], "extent": v["extent"],
                    "angle": v["angle"], "srcs": [a],
                }
    return out


def cell_of(x, y):
    ix = int(np.floor((x - XMIN) / GRID))
    iy = int(np.floor((y - YMIN) / GRID))
    if not (0 <= ix < N_X and 0 <= iy < N_Y):
        return None
    return (ix, iy)


def build(scene, p0, kappa, n_ref, seed):
    root, frames = load_frames(scene)
    rng = np.random.default_rng(seed)

    per_frame = {}
    for fr in frames:
        per_frame[fr] = frame_targets(root, fr)

    tasks = []
    stats = {"frames": 0, "cells_with_targets": 0, "tasks": 0,
             "task_targets": 0, "per_frame": []}

    prev_cells = {}
    for fr in frames:
        tgts = per_frame[fr]
        # 按格子聚合
        cells = defaultdict(set)
        for tid, v in tgts.items():
            c = cell_of(v["loc"][0], v["loc"][1])
            if c:
                cells[c].add(tid)

        nt = 0
        for c, ids in cells.items():
            n_c = len(ids)
            prev = prev_cells.get(c, set())
            sym = len(ids ^ prev)
            churn = sym / max(len(prev), 1) if prev else 1.0
            score = n_c / n_ref + kappa * churn
            # p0 作缩放：score=1（该格目标数正好等于 n_ref、无变化）时 p=p0
            p = 0.0 if n_c == 0 else min(1.0, p0 * score)
            if rng.random() < p:
                tasks.append({
                    "frame": fr, "cell": list(c),
                    "targets": sorted(ids),
                    "n_targets": n_c,
                    "score": round(float(score), 4),
                    "p": round(float(p), 4),
                })
                nt += 1
                stats["task_targets"] += n_c

        stats["frames"] += 1
        stats["cells_with_targets"] += len(cells)
        stats["tasks"] += nt
        stats["per_frame"].append({"frame": fr, "cells": len(cells), "tasks": nt})
        prev_cells = cells

    stats["task_rate"] = (stats["tasks"] / max(stats["cells_with_targets"], 1))
    stats["avg_tasks_per_frame"] = stats["tasks"] / max(stats["frames"], 1)
    stats["avg_targets_per_task"] = (stats["task_targets"] / stats["tasks"]) if stats["tasks"] else 0

    return tasks, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="1")
    ap.add_argument("--data-dir", default=DATA,
                    help="CooperScene 解包目录，其下有 <scene>/<agent>/ 子目录")
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--p0", type=float, default=0.2)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--n_ref", type=float, default=2.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    DATA = args.data_dir
    OUT = args.out_dir
    os.makedirs(OUT, exist_ok=True)
    tasks, stats = build(args.scene, args.p0, args.kappa, args.n_ref, args.seed)

    print(f"=== 场景 {args.scene}：p0={args.p0} kappa={args.kappa} n_ref={args.n_ref} seed={args.seed} ===")
    print(f"  帧数 {stats['frames']}")
    print(f"  有目标的格子-帧合计 {stats['cells_with_targets']}")
    print(f"  产生任务 {stats['tasks']} 个")
    print(f"  任务率（任务数 / 有目标格子帧）= {stats['task_rate']*100:.1f}%")
    print(f"  平均每帧任务数 {stats['avg_tasks_per_frame']:.2f}")
    print(f"  每个任务平均目标数 {stats['avg_targets_per_task']:.2f}")

    # 负载分布
    pf = np.array([x["tasks"] for x in stats["per_frame"]])
    print(f"\n  每帧任务数：均值 {pf.mean():.2f} 中位 {np.median(pf):.0f} "
          f"最小 {pf.min()} 最大 {pf.max()}")
    print(f"  零任务帧 {int((pf==0).sum())} / {len(pf)}")

    # 抽 3 个任务示例
    print(f"\n=== 任务示例 ===")
    for t in tasks[:3]:
        print(f"  帧 {t['frame']} 格子 {tuple(t['cell'])} "
              f"目标 {t['n_targets']} 个 {t['targets'][:5]} "
              f"score={t['score']} p={t['p']}")

    p = os.path.join(OUT, f"tasks_scene{args.scene}_p{args.p0}_s{args.seed}.json")
    json.dump({"config": vars(args), "stats": {k: v for k, v in stats.items() if k != "per_frame"},
               "tasks": tasks}, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n已存 {p}")

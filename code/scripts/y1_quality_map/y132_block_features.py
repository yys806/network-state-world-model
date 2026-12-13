#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-E：给每个块补 4 个点云特征（供质量映射扩充输入用）。

## 为什么做这个

现有质量映射每块只看到 7 个数（源类型、能量、字节、空间行、空间列），
这些量里**不含「这块点云里有没有车」**，而检测器只看这个。
实测：同帧同块数的两组块，质量差中位 0.165，57% 的组合内部差 >0.1 —— 现有输入不足以区分。

## 加哪 4 个（研究者 2026-12-13 20:17 批准扩字段）

| 字段 | 含义 | 为什么有用 |
|---|---|---|
| n_pts | 块内总点数 | 点少=空块或远距，检出率低 |
| z_span | 块内点云高度跨度（p95 - p5） | 车高约 1.5 m，跨度像车的块更可能有车 |
| z_high_frac | z 高于地面阈值以上的点占比 | 排除纯地面块 |
| density | 点数 / 块内非空体素数 | 密度太低检测器看不清 |

## 🔴 数据结构（2026-12-13 20:30 核实；第一版写错过一次）

`ego["processed_lidar_features_<abbr>_list"]` 的长度 = **该源的行数（智能体个数）**，
不是 75。每个元素是一个智能体的**全部体素**（坐标在整个 200×704 网格上）。
块要从里面按 `block_id = (row//48)*15 + (col//48)` 切出来。

## 关键：不跑检测器

只读 voxel_features / voxel_coords / voxel_num_points，纯 numpy 统计。
不跑模型前向，但需要 opencood 数据管道加载数据。

## 输出

{frame: {"V": [[4个数] * 75], "R": [...], "D": [...]}, ...}
每个源固定 75 块，索引 = block_id；空块为 [0,0,0,0]。

用法：
  python y132_block_features.py --data /home/ubuntu/val \
      --config /home/ubuntu/ckpt/v2xvit/config.yaml \
      --frames 140-239 --out /home/ubuntu/ckpt/y132_block_features.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

VOX, BLOCK_COLS, N_BLOCKS = 48, 15, 75
GRID_H, GRID_W = 200, 704
TYPES = (("vehicle", "veh", "V"), ("rsu", "rsu", "R"), ("drone", "drone", "D"))
# 地面高度阈值（自车系，z 向上）。车顶激光约 1.7-1.9 m，路面约 -1.9 m。
# 取 -1.55 m 作分界（路面 + 0.35 m 余量）。
Z_GROUND = -1.55


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def voxels_to_block_features(coords, feats, npts):
    """一个智能体的全部体素 → 75 块 × 4 个数。"""
    n = len(coords)
    require(feats.shape == (n, 32, 4), f"voxel_features shape {feats.shape}")
    require(npts.shape == (n,), f"voxel_num_points shape {npts.shape}")
    out = [[0.0, 0.0, 0.0, 0.0] for _ in range(N_BLOCKS)]
    if n == 0:
        return out
    z, row, col = coords.T
    require(bool(np.all((z == 0) & (row >= 0) & (row < GRID_H)
                        & (col >= 0) & (col < GRID_W))),
            "voxel coords out of grid")
    ids = (row // VOX) * BLOCK_COLS + (col // VOX)

    for bid in np.unique(ids):
        sel = ids == bid
        f, p = feats[sel], npts[sel]
        nv = int(sel.sum())
        tot = int(p.sum())
        if tot == 0:
            continue
        zs = [f[i, :int(p[i]), 2] for i in range(nv) if int(p[i]) > 0]
        if not zs:
            continue
        zz = np.concatenate(zs)
        out[int(bid)] = [
            float(tot),
            float(np.percentile(zz, 95) - np.percentile(zz, 5)),
            float((zz > Z_GROUND).mean()),
            float(tot) / float(nv),
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/ubuntu/val")
    ap.add_argument("--config", default="/home/ubuntu/ckpt/v2xvit/config.yaml")
    ap.add_argument("--frames", default="140-239")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="只跑前 N 帧")
    a = ap.parse_args()

    for d in ("/home/ubuntu", "/home/ubuntu/code"):
        if Path(d).is_dir() and d not in sys.path:
            sys.path.insert(0, d)

    import opencood.hypes_yaml.yaml_utils as yu
    from opencood.data_utils.datasets import build_dataset

    if "-" in a.frames:
        lo, hi = a.frames.split("-")
        frames = list(range(int(lo), int(hi) + 1))
    else:
        frames = [int(x) for x in a.frames.split(",")]
    if a.smoke:
        frames = frames[:a.smoke]
    print(f"目标帧：{len(frames)} 个（{frames[0]}–{frames[-1]}）")

    cfg = yu.load_yaml(a.config)
    cfg["root_dir"] = cfg["validate_dir"] = a.data
    dataset = build_dataset(cfg, visualize=False, train=False)
    require(tuple(dataset.agent_order) == tuple(n for n, _, _ in TYPES),
            f"source order {dataset.agent_order}")
    print(f"数据集加载完成：{len(dataset)} 帧可用")

    out = {}
    for idx, frame_no in enumerate(frames):
        sample = dataset[frame_no]
        ego = sample["ego"]
        row = {}
        for _, abbr, tag in TYPES:
            key = f"processed_lidar_features_{abbr}_list"
            if key not in ego:
                raise ValueError(f"frame {frame_no}: missing {key}")
            voxel_list = ego[key]
            # 同源多个智能体：按块合并（点数相加，z_span 取大，比例按点数加权）
            acc = [[0.0, 0.0, 0.0, 0.0] for _ in range(N_BLOCKS)]
            for block in voxel_list:
                per = voxels_to_block_features(
                    np.asarray(block["voxel_coords"]),
                    np.asarray(block["voxel_features"]),
                    np.asarray(block["voxel_num_points"]),
                )
                for b in range(N_BLOCKS):
                    if per[b][0] <= 0:
                        continue
                    if acc[b][0] <= 0:
                        acc[b] = list(per[b])
                    else:
                        n1, n2 = acc[b][0], per[b][0]
                        tot = n1 + n2
                        acc[b] = [
                            tot,
                            max(acc[b][1], per[b][1]),
                            (acc[b][2] * n1 + per[b][2] * n2) / tot,
                            (acc[b][3] * n1 + per[b][3] * n2) / tot,
                        ]
            row[tag] = acc
        out[str(frame_no)] = row
        if (idx + 1) % 10 == 0 or idx == len(frames) - 1:
            print(f"  [{idx+1}/{len(frames)}] 帧 {frame_no} 完成")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    n_nonempty = sum(1 for f in out.values() for s in f.values() for b in s if b[0] > 0)
    total = len(out) * len(TYPES) * N_BLOCKS
    print(f"\n完成 → {a.out}")
    print(f"非空块：{n_nonempty}/{total}（{100*n_nonempty/total:.1f}%）")


if __name__ == "__main__":
    main()

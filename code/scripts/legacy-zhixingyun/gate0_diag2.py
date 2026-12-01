#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gate 0 诊断 v2：定位「框内点数为 0」的真实原因。

一次跑四种约定组合，看哪种能把点云装进 GT 框：
  A yaw 按度、z 用 location.z + extent.z
  B yaw 按弧度、z 用 location.z + extent.z
  C yaw 按度、z 直接用 location.z（location 就是中心）
  D 完全不转 yaw（轴对齐）
判据：能让框内点数为正的那种组合，才是数据真实约定。
"""
import sys, glob, pickle
from pathlib import Path
import numpy as np

SCENE = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/data/airv2x/val/2025_05_06_08_16_50")
sys.path.insert(0, "/root/code")
from opencood.utils.transformation_utils import get_abs_world_pose, x1_to_x2  # noqa


def read_pcd_ascii(path, max_points=200000):
    pts, in_data = [], False
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not in_data:
                if line.startswith("DATA"):
                    in_data = True
                continue
            p = line.split()
            if len(p) < 3:
                continue
            try:
                pts.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                continue
            if len(pts) >= max_points:
                break
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def in_box(pts, c, half, yaw_rad):
    d = pts - c
    cs, sn = np.cos(-yaw_rad), np.sin(-yaw_rad)
    x = d[:, 0] * cs - d[:, 1] * sn
    y = d[:, 0] * sn + d[:, 1] * cs
    z = d[:, 2]
    return int(((np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (np.abs(z) <= half[2])).sum())


frames = sorted(glob.glob(str(SCENE / "timestamp_*")))
frame = frames[len(frames) // 2]
print("frame:", Path(frame).name)

ego_dir = None
for d in sorted(glob.glob(str(Path(frame) / "agent_*"))):
    m = pickle.load(open(Path(d) / "metadata.pkl", "rb"))
    if m["agent_type"] == "vehicle":
        ego_dir, ego_meta = d, m
        break

pts = read_pcd_ascii(Path(ego_dir) / "lidar.pcd")
print(f"ego {Path(ego_dir).name} 点数 {len(pts)}")

objs = pickle.load(open(Path(frame) / "objects.pkl", "rb"))
ego_pose = get_abs_world_pose(ego_meta["lidar"]["lidar_pose"], ego_meta["odometry"]["ego_pos"])
world_to_ego = x1_to_x2(ego_pose, [0, 0, 0, 0, 0, 0])
print("world_to_ego 形状:", np.asarray(world_to_ego).shape)

# 先看 yaw 字段的量级，判断是度还是弧度
yaws = [o["location"][4] for o in objs.values() if o.get("location") and len(o["location"]) > 4]
yaws = np.asarray(yaws, dtype=float)
print(f"\nlocation[4] 统计: 范围 [{yaws.min():.3f}, {yaws.max():.3f}], "
      f"绝对值中位 {np.median(np.abs(yaws)):.3f}, |值|>3.15 的 {int((np.abs(yaws)>3.15).sum())} 个")
print("  （若大量超过 3.15 说明是角度制；全在 ±3.15 内则更可能是弧度）")

def collect(z_mode, yaw_mode):
    rows = []
    for oid, o in objs.items():
        loc, ext = o.get("location"), o.get("extent")
        if not loc or not ext:
            continue
        c = np.array(loc[:3], dtype=float)
        half = np.array(ext, dtype=float)
        if z_mode == "plus":
            c[2] += half[2]
        c_ego = (world_to_ego @ np.hstack([c, [1.0]]))[:3]
        if yaw_mode == "deg":
            y = np.radians(float(loc[4]))
        elif yaw_mode == "rad":
            y = float(loc[4])
        else:
            y = 0.0
        rows.append((in_box(pts, c_ego, half, y), float(np.linalg.norm(c_ego[:2]))))
    return np.array(rows)

for tag, zm, ym in [("A 度+z半高", "plus", "deg"), ("B 弧度+z半高", "plus", "rad"),
                    ("C 度+原始z", "raw", "deg"), ("D 轴对齐+z半高", "plus", "none")]:
    r = collect(zm, ym)
    n, d = r[:, 0], r[:, 1]
    near = d < 50
    print(f"\n[{tag}] 全部 {len(n)} 框: 中位 {np.median(n):.0f}, ≥5点 {int((n>=5).sum())}, 最大 {n.max():.0f}"
          f" | 50m 内 {int(near.sum())} 框: 中位 {np.median(n[near]) if near.any() else 0:.0f}, "
          f"≥5点 {int((n[near]>=5).sum())}")

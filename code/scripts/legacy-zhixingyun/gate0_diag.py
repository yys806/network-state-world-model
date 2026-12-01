#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gate 0 诊断：把「跨源变换对不对」与「框约定对不对」分开。
先用 ego 自己的点云 + 自己的 GT（变换=单位矩阵），若这里就是 0，说明框约定写错了。
"""
import sys, glob, pickle
from pathlib import Path
import numpy as np

SCENE = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/data/airv2x/val/2025_05_06_08_16_50")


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


def in_box(pts, c, half, yaw_deg):
    d = pts - c
    t = np.radians(-yaw_deg)
    c_, s_ = np.cos(t), np.sin(t)
    x = d[:, 0] * c_ - d[:, 1] * s_
    y = d[:, 0] * s_ + d[:, 1] * c_
    z = d[:, 2]
    return int(((np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (np.abs(z) <= half[2])).sum())


frames = sorted(glob.glob(str(SCENE / "timestamp_*")))
frame = frames[len(frames) // 2]
print("frame:", Path(frame).name)

# 找一个 vehicle 作为 ego
ego_dir = None
for d in sorted(glob.glob(str(Path(frame) / "agent_*"))):
    m = pickle.load(open(Path(d) / "metadata.pkl", "rb"))
    if m["agent_type"] == "vehicle":
        ego_dir, ego_meta = d, m
        break

pts = read_pcd_ascii(Path(ego_dir) / "lidar.pcd")
print(f"ego {Path(ego_dir).name} 点数 {len(pts)}")
for i, ax in enumerate("xyz"):
    q = np.percentile(pts[:, i], [1, 50, 99])
    print(f"  {ax}: p1 {q[0]:8.2f}  p50 {q[1]:8.2f}  p99 {q[2]:8.2f}")

objs = pickle.load(open(Path(frame) / "objects.pkl", "rb"))
print(f"\nGT 共 {len(objs)} 个。ego 世界位姿: {ego_meta['odometry']['ego_pos']}")

# GT 在 ego 系：ego 朝向北(-89.9 yaw)，先看 GT 世界坐标与 ego 的距离分布
locs = np.array([o["location"][:3] for o in objs.values() if o.get("location")])
ego_xy = np.array(ego_meta["odometry"]["ego_pos"][:2])
dist = np.linalg.norm(locs[:, :2] - ego_xy, axis=1)
print(f"GT 到 ego 世界水平距离: 中位 {np.median(dist):.1f} m, 最小 {dist.min():.1f} m, "
      f"<20m 的 {int((dist<20).sum())} 个, <50m 的 {int((dist<50).sum())} 个")

# 用官方变换把 GT 投到 ego 系，挑最近的 10 个框，检查框内点数
sys.path.insert(0, "/root/code")
from opencood.utils.transformation_utils import get_abs_world_pose, x1_to_x2
ego_pose = get_abs_world_pose(ego_meta["lidar"]["lidar_pose"], ego_meta["odometry"]["ego_pos"])
world_to_ego = x1_to_x2(ego_pose, [0, 0, 0, 0, 0, 0])

rows = []
for oid, o in objs.items():
    loc, ext = o.get("location"), o.get("extent")
    if not loc or not ext:
        continue
    c = np.array(loc[:3], dtype=float)
    c[2] += float(ext[2])
    c_ego = (world_to_ego @ np.hstack([c, [1.0]]))[0, :3]
    half = np.array(ext, dtype=float)
    yaw = float(loc[4]) if len(loc) > 4 else 0.0
    n = in_box(pts, c_ego, half, yaw)
    rows.append((n, np.linalg.norm(c_ego[:2]), oid, c_ego, half, yaw))

rows.sort(key=lambda r: r[1])
print("\n最近 12 个 GT 框（ego 系）:")
print(f"{'点数':>5} {'距ego':>7} {'id':>6}  center(x,y,z)             half(x,y,z)        yaw")
for n, dd, oid, c, h, y in rows[:12]:
    print(f"{n:5d} {dd:7.2f} {str(oid):>6}  "
          f"({c[0]:7.2f},{c[1]:6.2f},{c[2]:5.2f})  ({h[0]:4.2f},{h[1]:4.2f},{h[2]:4.2f}) {y:7.2f}")

cnt = np.array([r[0] for r in rows])
print(f"\n全部 {len(cnt)} 框: 中位 {np.median(cnt):.0f}, ≥5点 {int((cnt>=5).sum())} 个, 最大 {cnt.max()}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gate 0 诊断 v3：暴力确定点云轴向约定。

若官方 x1_to_x2 变换正确，ego 自身点云（变换=单位阵）就该落进 GT 框。
现在它为 0，说明 pcd 的轴向与 GT/位姿的轴向不一致（UE4 左手系 vs CARLA 右手系常见）。
做法：对 ego 自身点云试 8 种平面变换，看哪种让框内点数最多。
"""
import sys, glob, pickle, itertools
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
ego_dir = None
for d in sorted(glob.glob(str(Path(frame) / "agent_*"))):
    m = pickle.load(open(Path(d) / "metadata.pkl", "rb"))
    if m["agent_type"] == "vehicle":
        ego_dir, ego_meta = d, m
        break

pts0 = read_pcd_ascii(Path(ego_dir) / "lidar.pcd")
objs = pickle.load(open(Path(frame) / "objects.pkl", "rb"))
ego_pose = get_abs_world_pose(ego_meta["lidar"]["lidar_pose"], ego_meta["odometry"]["ego_pos"])
world_to_ego = x1_to_x2([0, 0, 0, 0, 0, 0], ego_pose)

boxes = []
for oid, o in objs.items():
    loc, ext = o.get("location"), o.get("extent")
    if not loc or not ext:
        continue
    c = np.array(loc[:3], dtype=float)
    half = np.array(ext, dtype=float)
    c[2] += half[2]
    c_ego = (world_to_ego @ np.hstack([c, [1.0]]))[:3]
    if np.linalg.norm(c_ego[:2]) > 60:      # 只看 60 m 内，ego 一定看得见
        continue
    boxes.append((c_ego, half, np.radians(float(loc[4]))))

print(f"ego {Path(ego_dir).name} 点数 {len(pts0)}，60 m 内 GT {len(boxes)} 个\n")

# 8 种平面变换
def variants(p):
    yield "恒等", p
    yield "y取反", np.column_stack([p[:, 0], -p[:, 1], p[:, 2]])
    yield "x取反", np.column_stack([-p[:, 0], p[:, 1], p[:, 2]])
    yield "x,y都取反(转180)", np.column_stack([-p[:, 0], -p[:, 1], p[:, 2]])
    yield "x,y互换", np.column_stack([p[:, 1], p[:, 0], p[:, 2]])
    yield "互换后y取反", np.column_stack([p[:, 1], -p[:, 0], p[:, 2]])
    yield "互换后x取反", np.column_stack([-p[:, 1], p[:, 0], p[:, 2]])
    yield "互换后都取反", np.column_stack([-p[:, 1], -p[:, 0], p[:, 2]])

print(f"{'变换':<18} {'总框内点':>9} {'≥5点的框':>9} {'最大':>6}")
best = None
for name, p in variants(pts0):
    cnt = [in_box(p, c, h, y) for c, h, y in boxes]
    tot, ok, mx = sum(cnt), int(sum(1 for x in cnt if x >= 5)), max(cnt) if cnt else 0
    print(f"{name:<18} {tot:9d} {ok:9d} {mx:6d}")
    if best is None or tot > best[1]:
        best = (name, tot, ok, mx)
print(f"\n最佳: {best[0]}（总 {best[1]} 点，{best[2]} 个框 ≥5 点）")

# 再看最近的那个框的细节，判断是不是整体偏移
if boxes:
    c, h, y = min(boxes, key=lambda b: np.linalg.norm(b[0][:2]))
    d = np.linalg.norm(pts0[:, :2] - c[:2], axis=1)
    print(f"\n最近框 center(ego)=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}) half=({h[0]:.2f},{h[1]:.2f},{h[2]:.2f})")
    print(f"  最近点水平距离 {d.min():.2f} m；该框范围内点数(水平) "
          f"{int((d < np.hypot(h[0], h[1])).sum())}")
    zs = pts0[d < 3.0][:, 2]
    if len(zs):
        print(f"  该框附近点 z 范围 [{zs.min():.2f}, {zs.max():.2f}]，框 z 区间 "
              f"[{c[2]-h[2]:.2f}, {c[2]+h[2]:.2f}]")

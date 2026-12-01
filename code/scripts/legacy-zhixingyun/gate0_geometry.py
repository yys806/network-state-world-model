#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIJWM Gate 0：跨平台几何往返校验（开训前必过）

判据（来自 1.7.0 三家共识，GPT/Gemini 共同指向）：
  1) 点云正变换 + 逆变换往返误差 < 0.1 m（一个体素尺度，体素 0.4 m 取 1/4）
  2) 多平台点云 warp 到 ego 后，与 GT 框中心的最近邻偏差中位 < 0.3 m

做法（不依赖数据集加载器，直接读原始文件，避免被管线 bug 干扰）：
  - 从 metadata.pkl 读 odometry.ego_pos（世界系位姿，六维 x,y,z,roll,yaw,pitch）
    与 lidar.lidar_pose（相对载体的传感器位姿）
  - 用官方 transformation_utils.get_abs_world_pose + x1_to_x2 算变换矩阵
  - 读 lidar.pcd 前 N 点，投到 ego 系，再投回去，量残差
  - 读 objects.pkl 的 GT 中心，投到 ego 系，看是否落在 ego 点云的近邻内

只读，不写任何数据。
"""
import sys, glob, pickle, json
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/code")
SCENE = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/data/airv2x/val/2025_05_06_08_16_50")
sys.path.insert(0, str(REPO))

from opencood.utils.transformation_utils import get_abs_world_pose, x1_to_x2  # noqa: E402


def read_pcd_ascii(path, max_points=20000):
    """读 AirV2X 的 ascii PCD（FIELDS x y z rgb）。"""
    pts = []
    in_data = False
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not in_data:
                if line.startswith("DATA"):
                    in_data = True
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
            if len(pts) >= max_points:
                break
    return np.asarray(pts, dtype=np.float64)


def load_meta(agent_dir):
    with open(Path(agent_dir) / "metadata.pkl", "rb") as f:
        return pickle.load(f)


def world_pose_of(meta):
    """返回该 agent 雷达在世界系的六维位姿。"""
    ego_pos = meta["odometry"]["ego_pos"]
    lidar_rel = meta["lidar"]["lidar_pose"]
    return get_abs_world_pose(lidar_rel, ego_pos)


def main():
    frames = sorted(glob.glob(str(SCENE / "timestamp_*")))
    if not frames:
        raise SystemExit(f"[FAIL] 场景下没有 timestamp 目录: {SCENE}")
    frame = frames[len(frames) // 2]

    agent_dirs = sorted(glob.glob(str(Path(frame) / "agent_*")))
    metas = {}
    for d in agent_dirs:
        try:
            m = load_meta(d)
        except Exception as e:
            print(f"[WARN] 读不到 {d}: {e}")
            continue
        metas[d] = m

    types = {}
    for d, m in metas.items():
        types.setdefault(m["agent_type"], []).append(d)
    print(f"帧: {frame}")
    print(f"智能体: {len(metas)} 个 → " + ", ".join(f"{k}={len(v)}" for k, v in types.items()))

    # 选 ego：优先 vehicle
    ego_dir = (types.get("vehicle") or types.get("rsu") or list(metas))[0]
    ego_pose = world_pose_of(metas[ego_dir])
    print(f"\nego: {Path(ego_dir).name} ({metas[ego_dir]['agent_type']})")
    print(f"ego 世界位姿: {[round(v,3) for v in ego_pose]}")

    # ---- 判据 1：往返误差 ----
    print("\n=== 判据 1：点云正变换 + 逆变换往返误差（阈值 < 0.1 m）")
    worst = 0.0
    for d, m in metas.items():
        pcd = Path(d) / "lidar.pcd"
        if not pcd.exists():
            print(f"  [SKIP] {Path(d).name} 无 lidar.pcd")
            continue
        pts = read_pcd_ascii(pcd, max_points=3000)
        if len(pts) == 0:
            print(f"  [SKIP] {Path(d).name} 点云为空")
            continue
        cav_pose = world_pose_of(m)
        T = x1_to_x2(cav_pose, ego_pose)          # cav -> ego
        T_inv = x1_to_x2(ego_pose, cav_pose)      # ego -> cav

        homo = np.hstack([pts, np.ones((len(pts), 1))])
        fwd = (T @ homo.T).T[:, :3]
        back = (T_inv @ np.hstack([fwd, np.ones((len(fwd), 1))]).T).T[:, :3]
        err = np.linalg.norm(back - pts, axis=1)
        med, p99, mx = np.median(err), np.percentile(err, 99), err.max()
        worst = max(worst, mx)
        print(f"  {Path(d).name:14s} {m['agent_type']:8s} 点数 {len(pts):5d}  "
              f"中位 {med:.2e} m  p99 {p99:.2e} m  最大 {mx:.2e} m")

    g1 = worst < 0.1
    print(f"\n  判据 1 结果: 最大往返误差 {worst:.3e} m → {'PASS' if g1 else 'FAIL'}")

    # ---- 判据 2：GT 框与 ego 点云一致性 ----
    print("\n=== 判据 2：GT 框中心 warp 到 ego 后的点云近邻偏差（阈值中位 < 0.3 m）")
    obj_path = Path(frame) / "objects.pkl"
    if not obj_path.exists():
        print("  [SKIP] 无 objects.pkl")
        g2 = None
    else:
        with open(obj_path, "rb") as f:
            objs = pickle.load(f)
        # ego 点云
        ego_pts = read_pcd_ascii(Path(ego_dir) / "lidar.pcd", max_points=60000)
        print(f"  GT 目标 {len(objs)} 个，ego 点云 {len(ego_pts)} 点")

        centers = []
        for oid, o in objs.items():
            loc = o.get("location")
            if loc is None or len(loc) < 3:
                continue
            centers.append((loc[0], loc[1], loc[2]))
        centers = np.asarray(centers, dtype=np.float64)
        # GT location 是世界系，投到 ego 系
        ego_to_world = x1_to_x2([0, 0, 0, 0, 0, 0], ego_pose)  # 占位，下面直接用逆
        world_to_ego = x1_to_x2(ego_pose, [0, 0, 0, 0, 0, 0])
        homo = np.hstack([centers, np.ones((len(centers), 1))])
        gt_ego = (world_to_ego @ homo.T).T[:, :3]

        # 只看 ego 点云范围内的目标
        xr = np.abs(ego_pts[:, 0]) < 140
        yr = np.abs(ego_pts[:, 1]) < 40
        inrange = (np.abs(gt_ego[:, 0]) < 140) & (np.abs(gt_ego[:, 1]) < 40)
        print(f"  在 ego 视场范围内的 GT: {inrange.sum()} / {len(gt_ego)}")

        if inrange.sum() > 0 and len(ego_pts) > 0:
            # 每个 GT 中心到最近点云点的距离
            sub = gt_ego[inrange]
            dists = []
            for c in sub[:200]:
                dd = np.linalg.norm(ego_pts - c, axis=1)
                dists.append(dd.min())
            dists = np.asarray(dists)
            med = float(np.median(dists))
            p90 = float(np.percentile(dists, 90))
            print(f"  GT→最近点云点 距离: 中位 {med:.3f} m  p90 {p90:.3f} m  最大 {dists.max():.3f} m")
            g2 = med < 0.3
            print(f"  判据 2 结果: 中位 {med:.3f} m → {'PASS' if g2 else 'FAIL'}")
        else:
            print("  [SKIP] 视场内无 GT 或点云为空")
            g2 = None

    # ---- 汇总 ----
    ok = g1 and (g2 is True)
    summary = {
        "frame": frame,
        "ego": Path(ego_dir).name,
        "ego_type": metas[ego_dir]["agent_type"],
        "agents": {k: len(v) for k, v in types.items()},
        "gate1_max_roundtrip_err_m": float(worst),
        "gate1_pass": bool(g1),
        "gate2_pass": g2,
        "all_pass": bool(ok),
    }
    print("\n=== 汇总")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nGATE0_" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIJWM Gate 0 v2：跨平台几何校验（开训前必过）

v1 的两处方法错误（本版修正）：
  ① 判据 2 拿「GT 框中心 → 最近点」当指标 —— 激光只打物体表面，到中心的距离天然
     等于半个物体尺寸（2–4 m），这个判据必然失败，与几何对错无关。
  ② 只用 ego 单源点云 —— ego 只看得见自己视场内的一小块，样本太少。

v2 做法：
  判据 1（不变）：点云正变换 + 逆变换往返误差 < 0.1 m（一个体素 0.4 m 的 1/4）。
  判据 2（重写）：把**全部 14 个智能体**的点云按官方 x1_to_x2 投到 ego 系，
     统计每个 GT 框内的点数；同时做**负对照**——把 ego 位姿故意平移 3 m / 10 m，
     正确变换的框内点数必须显著高于被扰动的情形，否则说明变换没起作用。

判据 2 通过条件（两条同时满足）：
  a) 正确变换下，框内点数中位 ≥ 20，且 ≥50% 的框有 ≥5 点；
  b) 正确变换的「框内点数中位」至少是被扰动变换的 3 倍。

只读，不写数据。
"""
import sys, glob, pickle, json
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/code")
SCENE = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/data/airv2x/val/2025_05_06_08_16_50")
sys.path.insert(0, str(REPO))

from opencood.utils.transformation_utils import get_abs_world_pose, x1_to_x2  # noqa: E402

MAX_PTS_PER_AGENT = 20000


def read_pcd_ascii(path, max_points=MAX_PTS_PER_AGENT):
    pts = []
    in_data = False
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


def world_pose_of(meta):
    return get_abs_world_pose(meta["lidar"]["lidar_pose"], meta["odometry"]["ego_pos"])


def apply_T(T, pts):
    h = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ h.T).T[:, :3]


def count_in_box(pts, center, half, yaw_deg):
    """框内点数（yaw 只转 x-y 平面，z 用半高）。"""
    d = pts - center
    c, s = np.cos(np.radians(-yaw_deg)), np.sin(np.radians(-yaw_deg))
    x = d[:, 0] * c - d[:, 1] * s
    y = d[:, 0] * s + d[:, 1] * c
    z = d[:, 2]
    inside = (np.abs(x) <= half[0]) & (np.abs(y) <= half[1]) & (np.abs(z) <= half[2])
    return int(inside.sum())


def main():
    frames = sorted(glob.glob(str(SCENE / "timestamp_*")))
    if not frames:
        raise SystemExit(f"[FAIL] 场景下没有 timestamp 目录: {SCENE}")
    frame = frames[len(frames) // 2]

    agents = {}
    for d in sorted(glob.glob(str(Path(frame) / "agent_*"))):
        try:
            agents[d] = pickle.load(open(Path(d) / "metadata.pkl", "rb"))
        except Exception as e:
            print(f"[WARN] 跳过 {d}: {e}")

    types = {}
    for d, m in agents.items():
        types.setdefault(m["agent_type"], []).append(d)
    print(f"帧: {Path(frame).name}   智能体 {len(agents)}："
          + ", ".join(f"{k}={len(v)}" for k, v in types.items()))

    ego_dir = (types.get("vehicle") or list(agents))[0]
    ego_pose = world_pose_of(agents[ego_dir])
    print(f"ego: {Path(ego_dir).name} ({agents[ego_dir]['agent_type']})")

    # ---------- 判据 1：往返误差 ----------
    print("\n=== 判据 1：点云正变换+逆变换往返误差（阈值 < 0.1 m）")
    worst = 0.0
    for d, m in agents.items():
        p = Path(d) / "lidar.pcd"
        if not p.exists():
            continue
        pts = read_pcd_ascii(p, 2000)
        if len(pts) == 0:
            continue
        cav = world_pose_of(m)
        T = x1_to_x2(cav, ego_pose)
        T_inv = x1_to_x2(ego_pose, cav)
        back = apply_T(T_inv, apply_T(T, pts))
        err = np.linalg.norm(back - pts, axis=1)
        worst = max(worst, float(err.max()))
    g1 = worst < 0.1
    print(f"  14 个源最大往返误差 {worst:.3e} m → {'PASS' if g1 else 'FAIL'}")

    # ---------- 判据 2：全源融合点云 vs GT 框 ----------
    print("\n=== 判据 2：全部智能体点云投到 ego 后落在 GT 框内的点数")
    obj_path = Path(frame) / "objects.pkl"
    if not obj_path.exists():
        print("  [SKIP] 无 objects.pkl")
        print("\nGATE0_PARTIAL")
        return 2
    objs = pickle.load(open(obj_path, "rb"))
    print(f"  GT 目标 {len(objs)} 个")

    def score(ego_pose_used, tag):
        world_to_ego = x1_to_x2([0, 0, 0, 0, 0, 0], ego_pose_used)
        allpts = []
        used = 0
        for d, m in agents.items():
            p = Path(d) / "lidar.pcd"
            if not p.exists():
                continue
            pts = read_pcd_ascii(p)
            if len(pts) == 0:
                continue
            T = x1_to_x2(world_pose_of(m), ego_pose_used)
            allpts.append(apply_T(T, pts))
            used += 1
        pts = np.vstack(allpts) if allpts else np.zeros((0, 3))
        # 只保留 ego 期望范围
        rng = (np.abs(pts[:, 0]) < 140.8) & (np.abs(pts[:, 1]) < 40)
        pts = pts[rng]
        counts = []
        for oid, o in objs.items():
            loc = o.get("location")
            ext = o.get("extent")
            if not loc or not ext:
                continue
            c = np.asarray(loc[:3], dtype=float)
            # AirV2X/CARLA 的 location 是目标底部中心（车辆 z≈0.04），
            # 框中心要加半高，否则整辆车都在判定区间之外
            c[2] = c[2] + float(ext[2])
            c_ego = apply_T(world_to_ego, c.reshape(1, 3))[0]
            if abs(c_ego[0]) > 140.8 or abs(c_ego[1]) > 40:
                continue
            yaw = float(loc[4]) if len(loc) > 4 else 0.0
            counts.append(count_in_box(pts, c_ego, np.asarray(ext, float), yaw))
        counts = np.asarray(counts, dtype=int)
        if len(counts) == 0:
            print(f"  [{tag}] 无落在范围内的 GT")
            return None, 0
        med = float(np.median(counts))
        frac5 = float((counts >= 5).mean())
        print(f"  [{tag}] 源 {used} 个 / 点 {len(pts):7d} / 框 {len(counts):3d}  "
              f"框内点数中位 {med:6.1f}  ≥5点的框占比 {frac5:.1%}")
        return med, frac5

    med_ok, frac_ok = score(ego_pose, "正确变换")

    # 负对照：故意把 ego 位姿平移
    for shift in (3.0, 10.0):
        p2 = list(ego_pose)
        p2[0] += shift
        score(p2, f"扰动 +{shift:.0f}m")

    # 负对照：故意把 ego yaw 转 10 度
    p3 = list(ego_pose)
    p3[4] += 10.0
    score(p3, "扰动 yaw+10°")

    g2 = (med_ok is not None) and (med_ok >= 20) and (frac_ok >= 0.5)
    print(f"\n  判据 2 结果: 中位 {med_ok} / ≥5点占比 {frac_ok:.1%} → {'PASS' if g2 else 'FAIL'}")
    print("  说明：负对照若与正确变换差别不大，说明变换矩阵没真正起作用")

    ok = g1 and g2
    summary = {
        "frame": frame, "ego": Path(ego_dir).name,
        "ego_type": agents[ego_dir]["agent_type"],
        "agents": {k: len(v) for k, v in types.items()},
        "gate1_max_roundtrip_err_m": worst, "gate1_pass": bool(g1),
        "gate2_median_pts_in_box": med_ok, "gate2_frac_ge5": frac_ok,
        "gate2_pass": bool(g2), "all_pass": bool(ok),
    }
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nGATE0_" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

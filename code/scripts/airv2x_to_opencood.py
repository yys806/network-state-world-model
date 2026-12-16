# -*- coding: utf-8 -*-
"""
AirV2X-Perception → 我们 V2U4Real(OpenCOOD) 管线的格式转换

关键点（2026-11-17 实测确认）：
  1. 雷达世界位姿 = odometry.ego_pos + lidar.lidar_pose（逐元素相加，
     即 AirV2X 的 get_abs_world_pose）。漏掉这一层会整体错 2 米。
  2. AirV2X 的 extent 是半长宽高，我们的 create_bbx 内部要 /2，所以写进 yaml 要 ×2。
  3. AirV2X 的 location 是 6 维 [x, y, z, roll, yaw, pitch]，要拆成 location[:3] 与 angle。
  4. 只保留 filter_objects 认的动态类（class 1–6），静态物 7/8/9 丢掉。
  5. cav 编号：1 = ego（选一辆车），2–6 = 5 架无人机，7 起 = 其余车辆与路侧。
     我们配置里 max_cav=6，所以默认只取 ego + 5 机。

用法：
  python airv2x_to_opencood.py --split test --out <输出目录>
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import glob
import os
import pickle
import shutil

import numpy as np
import yaml

DYNAMIC_CLASSES = [1, 2, 3, 4, 5, 6]


def load_pkl(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def lidar_world_pose(meta):
    """与 AirV2X get_abs_world_pose 一致：两个 6 维位姿逐元素相加。"""
    rel = np.asarray(meta["lidar"]["lidar_pose"], float).ravel()
    body = np.asarray(meta["odometry"]["ego_pos"], float).ravel()
    return (rel + body).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(_repo / "dataset/airv2x/data/mini"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lidar_type", default="m1")
    ap.add_argument("--max_sources", type=int, default=6,
                    help="含 ego 在内最多几个源（对应配置的 max_cav）")
    args = ap.parse_args()

    ts_dirs = sorted(glob.glob(os.path.join(args.src, args.split, "timestamp_*")))
    if not ts_dirs:
        raise SystemExit(f"没找到时间戳：{args.src}/{args.split}")
    print(f"{args.split}: {len(ts_dirs)} 个时间戳")

    out_root = os.path.join(args.out, args.split)
    if os.path.isdir(out_root):
        shutil.rmtree(out_root)

    for ts in ts_dirs:
        agents = sorted(d for d in os.listdir(ts) if d.startswith("agent_"))
        metas = {a: load_pkl(os.path.join(ts, a, "metadata.pkl")) for a in agents}
        types = {a: metas[a]["agent_type"] for a in agents}

        # ego 取 id 最小的车，保证可复现
        ego = sorted(a for a in agents if types[a] == "vehicle")[0]
        drones = sorted(a for a in agents if types[a] == "drone")
        other_veh = [a for a in agents if types[a] == "vehicle" and a != ego]
        rsus = sorted(a for a in agents if types[a] == "rsu")
        order = [ego] + drones + other_veh + rsus
        order = order[: args.max_sources]

        scene = os.path.join(out_root, os.path.basename(ts))
        objs = load_pkl(os.path.join(ts, "objects.pkl"))
        dyn = {k: v for k, v in objs.items() if v.get("class") in DYNAMIC_CLASSES}

        for idx, a in enumerate(order, start=1):
            cav = str(idx)
            cav_dir = os.path.join(scene, cav)
            pcd_dir = os.path.join(cav_dir, args.lidar_type)
            yml_dir = os.path.join(cav_dir, "yaml", args.lidar_type)
            os.makedirs(pcd_dir, exist_ok=True)
            os.makedirs(yml_dir, exist_ok=True)

            frame = os.path.basename(ts).replace("timestamp_", "")
            # 拷点云
            src_pcd = os.path.join(ts, a, "lidar.pcd")
            shutil.copyfile(src_pcd, os.path.join(pcd_dir, frame + ".pcd"))

            # 写 yaml
            meta = metas[a]
            vehicles = {}
            for oid, o in dyn.items():
                loc = np.asarray(o["location"], float).ravel()
                cen = np.asarray(o["center"], float).ravel()
                ext = np.asarray(o["extent"], float).ravel()
                vehicles[str(oid)] = {
                    "angle": [float(loc[3]), float(loc[4]), float(loc[5])],
                    "center": [float(cen[0]), float(cen[1]), float(cen[2])],
                    "extent": [float(ext[0] * 2), float(ext[1] * 2), float(ext[2] * 2)],
                    "location": [float(loc[0]), float(loc[1]), float(loc[2])],
                    "obj_type": "Car",
                    "speed": float(o.get("speed", 0.0)),
                }
            doc = {
                "ego_speed": float(np.asarray(meta["odometry"].get("ego_speed", 0.0)).ravel()[0]),
                "lidar_pose": lidar_world_pose(meta),
                "vehicles": vehicles,
            }
            with open(os.path.join(yml_dir, frame + ".yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(doc, f, allow_unicode=True)

        print(f"  {os.path.basename(ts)}: ego={ego}  源 {len(order)} 个 "
              f"({', '.join(types[a] for a in order)})  目标 {len(dyn)}")

    print(f"\n输出：{out_root}")


if __name__ == "__main__":
    main()

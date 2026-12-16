"""把多个 V2U4Real 场景的 agent 合成一个多 CAV 场景（供 OpenCOOD 当多源协同数据用）。

背景
----
V2U4Real 每个场景只有 1 车（agent-1）+ 1 机（agent-2）。要研究「多源争抢带宽时先传谁」，
至少需要 4 车 2 机。这里把不同场景的 agent 拼进同一个 OpenCOOD 场景目录，cav_id 重新编号。

关键取舍（必读）
--------------
不同场景的 lidar_pose 属于各自的局部坐标系，直接拼会导致目标在融合时位置错乱。
第一版**不做几何配准**，只把各源当作「同一区域的多个观测源」：
  - 各自的 lidar_pose 原样保留（融合框架会按它转到 world 再转到 ego）
  - 目标各自留原本位置（不重算）
这样做的后果是融合后目标会分布在几片互不重叠的区域，AP 的绝对值**不可与真实协同结果相比**，
它只用来检验：
  ① 管线能否带上多源跑起来；
  ② 「延迟分配」在资源真正紧张时有没有影响。
要出可写论文的数，必须做几何配准（把各源变换到统一世界坐标），那是下一步。

用法
----
  python build_multi_cav_scene_v1.py --cars 3 --uavs 1 --out 2025-07-17-multi_6cav
"""
from __future__ import annotations

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[2]


import argparse
import glob
import os
import shutil

CACHE = str(_repo / "dataset/pijwm-v2u4real")
VAL_OUT = r"D:\shen\PKU\PIJWM\code\artifacts\v2u4real\val"


def list_scenes():
    """返回 {scene: {agent_id: tar路径}}，只含已下载的。"""
    out = {}
    for p in sorted(glob.glob(os.path.join(CACHE, "*.tar.zst"))):
        base = os.path.basename(p).replace(".tar.zst", "")
        if "__agent-" not in base:
            continue
        scene, agent = base.split("__agent-")
        out.setdefault(scene, {})[int(agent)] = p
    return out


def extract_agent(tar_path, dst_dir, limit=None):
    """解出某个 agent 的 ouster pcd + yaml，按时间戳排序后重命名为帧号。"""
    import re
    import subprocess
    import tempfile

    names = subprocess.run(["tar", "--zstd", "-tf", tar_path],
                           capture_output=True, text=True).stdout.splitlines()
    picked = [n for n in names if "/ouster/" in n and (n.endswith(".pcd") or n.endswith(".yaml"))]
    if not picked:
        return 0
    with tempfile.TemporaryDirectory() as td:
        B = 200
        for i in range(0, len(picked), B):
            subprocess.run(["tar", "--zstd", "-xf", tar_path, "-C", td] + picked[i:i + B],
                           capture_output=True)
        pcds, yamls = {}, {}
        for n in picked:
            m = re.search(r"([\d.]+)\.(pcd|yaml)$", n)
            if not m:
                continue
            t = float(m.group(1))
            src = os.path.join(td, n)
            if not os.path.exists(src):
                continue
            with open(src, "rb") as f:
                blob = f.read()
            (pcds if n.endswith(".pcd") else yamls)[t] = blob
    frames = sorted(set(pcds) & set(yamls))
    if limit:
        frames = frames[:limit]
    od = os.path.join(dst_dir, "ouster")
    yd = os.path.join(dst_dir, "yaml", "ouster")
    os.makedirs(od, exist_ok=True)
    os.makedirs(yd, exist_ok=True)
    for i, t in enumerate(frames, 1):
        name = f"{i:06d}"
        with open(os.path.join(od, name + ".pcd"), "wb") as f:
            f.write(pcds[t])
        with open(os.path.join(yd, name + ".yaml"), "wb") as f:
            f.write(yamls[t])
    return len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", type=int, default=3, help="额外取几个车（总车数 = cars + 1 if 已有）")
    ap.add_argument("--uavs", type=int, default=1)
    ap.add_argument("--out", default="2025-07-17-multi_6cav")
    ap.add_argument("--limit", type=int, default=None, help="只取前 N 帧（冒烟用）")
    args = ap.parse_args()

    scenes = list_scenes()
    print("已下载场景:", {k: sorted(v) for k, v in scenes.items()})

    # 选源：车优先用 agent-1，机用 agent-2；已包含 17-42_7
    car_pool = [(s, a) for s, ags in scenes.items() for a in ags if a == 1]
    uav_pool = [(s, a) for s, ags in scenes.items() for a in ags if a == 2]
    print(f"可用车 {len(car_pool)}、可用机 {len(uav_pool)}")

    picks = []
    picks += [("car", s, a) for s, a in car_pool[: args.cars + 1]]
    picks += [("uav", s, a) for s, a in uav_pool[: args.uavs + 1]]
    print("选用:", picks)

    out_scene = os.path.join(VAL_OUT, args.out)
    if os.path.exists(out_scene):
        shutil.rmtree(out_scene)
    os.makedirs(out_scene)

    frames_per = {}
    for idx, (kind, scene, agent) in enumerate(picks, 1):
        dst = os.path.join(out_scene, str(idx))
        n = extract_agent(scenes[scene][agent], dst, limit=args.limit)
        frames_per[idx] = n
        print(f"  cav {idx} <- {kind} {scene}/agent-{agent}: {n} 帧")

    kept = min(frames_per.values())
    print(f"\n各源帧数 {frames_per}，统一截到 {kept} 帧")
    for idx in frames_per:
        od = os.path.join(out_scene, str(idx), "ouster")
        yd = os.path.join(out_scene, str(idx), "yaml", "ouster")
        for d in (od, yd):
            for f in sorted(glob.glob(os.path.join(d, "*"))):
                stem = os.path.splitext(os.path.basename(f))[0]
                if int(stem) > kept:
                    os.remove(f)
    print("合成场景:", out_scene)


if __name__ == "__main__":
    main()

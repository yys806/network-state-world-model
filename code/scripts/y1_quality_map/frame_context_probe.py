#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.4.7 帧级可观测量抽取（纯 CPU，不碰 GPU）。

只抽"决策时刻真实可见"的量，严禁任何真值派生量：
  - 场景运动：全 agent 的平均/最大速度、平均 |Δyaw|（按帧差分）
  - 候选规模：来自 s9_age_merged.json 的 greedy 行（layer 40k）
      k_ref / bytes_ref / 能量 p95 / 能量中位 / n_src（不同 (type,src) 数）

输出 /home/ubuntu/ckpt/frame_ctx.json
"""
import glob
import json
import os
import pickle
import statistics
import sys

ROOT = "/home/ubuntu/val/2025_05_06_08_16_50"
AGE = "/home/ubuntu/ckpt/s9v3/s9_age_merged.json"
OUT = "/home/ubuntu/ckpt/frame_ctx.json"
FRAMES = range(140, 240)
LAYER = "40k"


def yaw_of(pose):
    try:
        return float(pose[4])
    except Exception:
        return None


def main() -> int:
    # 1) 候选规模（无需读点云）
    gen = json.load(open(AGE, encoding="utf-8"))
    cand = {}
    for r in gen["zero_rows"]:
        if str(r.get("layer")) != LAYER:
            continue
        fr = int(r["frame"])
        if fr not in FRAMES:
            continue
        slots = r.get("slots") or []
        energies = [float(s[4]) for s in slots if len(s) > 4]
        srcs = {(s[0], s[1]) for s in slots}
        cand[fr] = {
            "k_ref": len(slots),
            "bytes_ref": float(r.get("bytes") or 0),
            "energy_p95": float(sorted(energies)[min(len(energies) - 1, int(0.95 * len(energies)))]) if energies else 0.0,
            "energy_med": float(statistics.median(energies)) if energies else 0.0,
            "n_src_cand": len(srcs),
        }

    # 2) 场景运动（读 metadata，按帧）
    out = {}
    missing = []
    for i, fr in enumerate(FRAMES):
        d = os.path.join(ROOT, f"timestamp_{fr:06d}")
        if not os.path.isdir(d):
            missing.append(fr)
            continue
        speeds, yaws = [], []
        for md in glob.glob(os.path.join(d, "agent_*", "metadata.pkl")):
            try:
                m = pickle.load(open(md, "rb"))
            except Exception:
                continue
            odo = m.get("odometry") or {}
            v = odo.get("ego_speed")
            if isinstance(v, (int, float)):
                speeds.append(float(v))
            lp = (m.get("lidar") or {}).get("lidar_pose")
            if lp is not None:
                y = yaw_of(lp)
                if y is not None:
                    yaws.append(y)
        c = cand.get(fr, {})
        out[fr] = {
            **c,
            "speed_mean": float(statistics.mean(speeds)) if speeds else 0.0,
            "speed_max": float(max(speeds)) if speeds else 0.0,
            "n_agents": len(speeds),
            "yaw_mean": float(statistics.mean(yaws)) if yaws else 0.0,
        }
        if (i + 1) % 20 == 0:
            print(f"frames {i+1}/{len(list(FRAMES))}", flush=True)

    # 3) yaw 差分 → 转弯强度（帧序）
    ordered = sorted(out)
    prev = None
    for fr in ordered:
        if prev is not None:
            dy = out[fr]["yaw_mean"] - out[prev]["yaw_mean"]
            dy = (dy + 180.0) % 360.0 - 180.0
            out[fr]["yaw_rate_abs"] = abs(dy)
        else:
            out[fr]["yaw_rate_abs"] = 0.0
        prev = fr

    payload = {"layer": LAYER, "frames": [min(FRAMES), max(FRAMES)],
               "n": len(out), "missing_frames": missing, "rows": out,
               "note": "仅可观测量；严禁真值派生量进入特征"}
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT, "| 帧数", len(out), "| 缺失", missing[:5])
    return 0


if __name__ == "__main__":
    sys.exit(main())

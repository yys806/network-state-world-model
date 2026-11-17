"""按「有限带宽 + 排队」算出每个源每一帧该延迟几帧（E24）。

为什么要它
----------
官方异步模型是「所有源一律延迟 async_overhead/100 帧」（我们这里是 8 帧），
不看距离、不看谁更重要、不看谁在排队。

这张表换成物理驱动：
  每个源每帧产生一个特征包（大小 S Mb），融合端每帧只有 B Mb 的预算，
  包按价值排队，传完才算到达，到达时刻与产生时刻之差就是延迟帧数。

三种策略（用于对照）
--------------
  official  —— 所有包一律 DELAY_OFFICIAL 帧（复刻官方）
  random    —— 每包随机，均值对齐 official
  value     —— 按价值排队：价值高的先传（我们的方法，v1 价值 = 该源当帧目标数）

输出
----
  CSV: cav_id, frame, delay_frames, value, strategy
          frame 从 0 开始（与 OpenCOOD 的 timestamp_index 对齐）

用法
----
  python build_delay_table_v1.py --strategy value --budget 0.199
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import yaml

VAL_ROOT = r"D:\shen\PKU\PIJWM\code\artifacts\v2u4real\val\2025-07-17-17-42_7"
OUT_DIR = r"D:\shen\PKU\PIJWM\code\artifacts\delay_tables"
OBJ_TYPES = {"Car", "Cyclist", "Truck"}

PKT_MB = 1.06          # 每个特征包的大小（与 where2comm 配置里的 data_size 一致）
DELAY_OFFICIAL = 8     # 官方 sim 模式：async_overhead 800 ms / 100 ms 每帧 = 8 帧


def load_targets(yaml_path):
    """返回该帧该视角下计入指标的目标数（Car/Cyclist/Truck）。"""
    with open(yaml_path, encoding="utf-8") as f:
        y = yaml.safe_load(f) or {}
    vehicles = y.get("vehicles") or {}
    return sum(1 for v in vehicles.values() if (v or {}).get("obj_type") in OBJ_TYPES)


def collect_frames():
    """返回 [(frame_idx, {cav_id: value}), ...]，按帧号排序。"""
    frames = []
    cav_dirs = sorted(glob.glob(os.path.join(VAL_ROOT, "*", "yaml", "ouster")))
    if not cav_dirs:
        raise SystemExit(f"没找到数据目录：{VAL_ROOT}")
    # 以帧文件名为准对齐各源
    per_cav = {}
    for d in cav_dirs:
        cav_id = os.path.basename(os.path.dirname(os.path.dirname(d)))
        files = sorted(glob.glob(os.path.join(d, "*.yaml")))
        per_cav[cav_id] = files
    n = min(len(v) for v in per_cav.values())
    for i in range(n):
        frames.append((i, {c: load_targets(per_cav[c][i]) for c in per_cav}))
    return frames


def schedule_value(frames, budget_mb):
    """按价值排队：每帧把预算分给价值最高的未完成包，返回 {(cav, frame): delay}。

    模型：每个包需要 PKT_MB/budget_mb 帧的独占服务时间；服务是连续的，
    包在「开始服务」到「服务完成」之间一直未到达。
    """
    serve_frames = PKT_MB / budget_mb          # 一个包需要多少帧的传输时间
    delays = {}
    # 每个源的待传队列；按帧推进，每帧服务价值最高的那个源的队首包
    queue = {c: [] for c in frames[0][1]}
    remaining = {}                              # (cav, frame) -> 还需多少帧
    finish = {}                                 # (cav, frame) -> 完成时刻

    max_frame = len(frames)
    for t in range(max_frame + int(serve_frames * 2) + 5):
        # 新包入队
        if t < max_frame:
            _, vals = frames[t]
            for cav, v in vals.items():
                queue[cav].append((t, v))
                remaining[(cav, t)] = serve_frames
        # 本帧服务：在所有源队首里挑价值最高的
        heads = [(cav, q[0]) for cav, q in queue.items() if q]
        if heads:
            cav, (fidx, val) = max(heads, key=lambda x: (x[1][1], -x[1][0]))
            remaining[(cav, fidx)] -= 1.0
            if remaining[(cav, fidx)] <= 1e-9:
                finish[(cav, fidx)] = t + 1
                queue[cav].pop(0)
        # 全部完成就停
        if t >= max_frame and not any(queue.values()):
            break

    for (cav, fidx), fin in finish.items():
        delays[(cav, fidx)] = max(0, fin - fidx)
    # 没传完的（理论上不该有）按最大延迟处理
    for cav in queue:
        for fidx, _ in queue[cav]:
            delays[(cav, fidx)] = int(serve_frames * 2 + max_frame)
    return delays, serve_frames


def schedule_official(frames):
    return {(c, f): DELAY_OFFICIAL for f, vals in frames for c in vals}


def schedule_random(frames, seed=20261116):
    import numpy as np
    rng = np.random.default_rng(seed)
    return {(c, f): int(min(DELAY_OFFICIAL, rng.exponential(DELAY_OFFICIAL)))
            for f, vals in frames for c in vals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="value", choices=["value", "official", "random"])
    ap.add_argument("--budget", type=float, default=0.199,
                    help="每帧可传的 Mb 数；越小越紧张。默认 0.199 使平均延迟≈8 帧")
    args = ap.parse_args()

    frames = collect_frames()
    values = {(c, f): v for f, vals in frames for c, v in vals.items()}
    print(f"帧数 {len(frames)}，源 {sorted(frames[0][1])}，包大小 {PKT_MB} Mb，预算 {args.budget} Mb/帧")

    if args.strategy == "official":
        delays = schedule_official(frames)
        note = f"官方固定 {DELAY_OFFICIAL} 帧"
    elif args.strategy == "random":
        delays = schedule_random(frames)
        note = "随机（均值对齐官方）"
    else:
        delays, serve = schedule_value(frames, args.budget)
        note = f"按价值排队，每包需 {serve:.2f} 帧传输"

    import statistics
    dvals = list(delays.values())
    print(f"策略={args.strategy}（{note}）")
    print(f"延迟帧数：均值 {statistics.mean(dvals):.2f}、中位 {statistics.median(dvals):.0f}、"
          f"最小 {min(dvals)}、最大 {max(dvals)}")
    for cav in sorted(frames[0][1]):
        sub = [d for (c, _), d in delays.items() if c == cav]
        vsub = [v for (c, _), v in values.items() if c == cav]
        print(f"  源 {cav}: 延迟均值 {statistics.mean(sub):.2f}，目标数均值 {statistics.mean(vsub):.2f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"delay_{args.strategy}_b{args.budget:.3f}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cav_id", "frame", "delay_frames", "value", "strategy"])
        for (cav, fidx), d in sorted(delays.items(), key=lambda x: (x[0][1], x[0][0])):
            w.writerow([cav, fidx, d, values.get((cav, fidx), ""), args.strategy])
    print("写出:", out)


if __name__ == "__main__":
    main()

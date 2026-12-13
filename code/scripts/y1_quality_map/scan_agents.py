# -*- coding: utf-8 -*-
"""1.0.12 扫描：各 agent 类型/速度/在线情况 + 目标存活帧数（用于定隔离带与测试集独立性）"""
import os, glob, pickle, json, collections
import numpy as np

ROOT = "/home/ubuntu/val/2025_05_06_08_16_50"
dirs = sorted(glob.glob(os.path.join(ROOT, "timestamp_*")))

agents = collections.defaultdict(dict)   # aid -> {frame: (type, speed, pos)}
obj_frames = collections.defaultdict(set)  # obj_id -> {frames}
per_frame_gt = []

for i, td in enumerate(dirs):
    gt_this = set()
    for ap in glob.glob(os.path.join(td, "agent_*", "metadata.pkl")):
        aid = os.path.basename(os.path.dirname(ap))
        try:
            m = pickle.load(open(ap, "rb"))
        except Exception:
            continue
        odo = m.get("odometry", {})
        agents[aid][i] = (m.get("agent_type"), float(odo.get("ego_speed", np.nan)),
                          odo.get("ego_pos", [np.nan]*6))
        # 目标：metadata 里若有 objects/labels 就取 id
        for key in ("objects", "labels", "gt_boxes", "annotations"):
            v = m.get(key)
            if isinstance(v, (list, tuple)):
                for o in v:
                    oid = o.get("id") or o.get("obj_id") if isinstance(o, dict) else None
                    if oid is not None:
                        obj_frames[oid].add(i); gt_this.add(oid)
    per_frame_gt.append(len(gt_this))

print(f"帧 {len(dirs)}，agent {len(agents)} 个")
kinds = collections.Counter(v[0] for a in agents.values() for v in a.values())
print("agent 类型分布：", dict(kinds))
print("\n=== 每个 agent 的在线帧数与运动 ===")
print("agent          类型      在线帧   速度中位  速度>0.05 占比  位置跨度(m)")
for aid, d in sorted(agents.items(), key=lambda kv: -len(kv[1]))[:15]:
    sp = np.array([v[1] for v in d.values()], dtype=float)
    pos = np.array([v[2][:2] for v in d.values()], dtype=float)
    span = float(np.linalg.norm(pos.max(0) - pos.min(0))) if len(pos) else float("nan")
    t = next(iter(d.values()))[0]
    print(f"{aid:14s} {str(t):8s} {len(d):7d}  {np.nanmedian(sp):8.3f}  {np.mean(sp>0.05):12.1%}  {span:10.2f}")

print(f"\n=== 目标存活 ===")
if obj_frames:
    L = np.array([len(v) for v in obj_frames.values()])
    print(f"目标 {len(L)} 个，存活帧数分位 25/50/75/90/最大: {np.percentile(L,[25,50,75,90,100]).astype(int).tolist()}")
    print(f"存活>=20 帧的目标数: {(L>=20).sum()}")
else:
    print("metadata 里没有目标 id，需从 objects.pkl 取（本脚本未做）")
print(f"每帧 GT 数中位 {np.median(per_frame_gt):.0f}，范围 {min(per_frame_gt)}-{max(per_frame_gt)}")

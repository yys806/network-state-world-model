# -*- coding: utf-8 -*-
"""1.0.13 目标存活帧数（每 5 帧抽一次，用数据集读真标注）"""
import sys, json, collections
import numpy as np
sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
print("数据集", len(ds), flush=True)

ids = collections.defaultdict(list)
per_frame = {}
for i in range(0, len(ds), 5):
    s = ds[i]
    ego = s["ego"]
    oid = ego.get("object_ids")
    n = len(ego.get("object_bbx_center", []))
    per_frame[i] = n
    if oid is not None:
        for o in np.asarray(oid).reshape(-1):
            ids[int(o)].append(i)
    if i % 100 == 0:
        print(f"  {i}/{len(ds)}", flush=True)

L = np.array([len(v) for v in ids.values()]) * 5   # 折算回帧
print(f"\n目标 {len(L)} 个（每5帧抽样，存活帧数已×5）")
print("存活帧数分位 25/50/75/90/100:", np.percentile(L, [25, 50, 75, 90, 100]).astype(int).tolist())
print(f"存活 >=20 帧: {(L>=20).sum()} 个；>=50 帧: {(L>=50).sum()} 个")
cnt = np.array(list(per_frame.values()))
print(f"每帧标注数 中位 {np.median(cnt):.0f} 范围 {cnt.min()}-{cnt.max()}")
# 分段 GT 密度（运动 vs 静止）
seg = {"运动 100-499": [v for k, v in per_frame.items() if 100 <= k <= 499],
       "静止 800-1099": [v for k, v in per_frame.items() if 800 <= k <= 1099]}
for k, v in seg.items():
    if v: print(f"{k}: 每帧标注中位 {np.median(v):.0f} 均值 {np.mean(v):.1f} (n={len(v)} 帧)")
json.dump(dict(per_frame={str(k): int(v) for k, v in per_frame.items()},
               surv={str(k): [int(x) for x in v] for k, v in ids.items()}),
          open("/home/ubuntu/gt_surv.json", "w"))
print("已存 /home/ubuntu/gt_surv.json")

# -*- coding: utf-8 -*-
"""1.1.3 目标存活帧数（修正版：用 object_bbx_mask 过滤补零）"""
import sys, json, collections
import numpy as np
sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)

ids = collections.defaultdict(list)
per_frame = {}
for i in range(0, len(ds), 5):
    ego = ds[i]["ego"]
    oid = np.asarray(ego.get("object_ids")).reshape(-1)
    mask = np.asarray(ego.get("object_bbx_mask")).reshape(-1).astype(bool)
    valid = oid[mask] if mask.shape == oid.shape else oid
    per_frame[i] = int(valid.shape[0])
    for o in valid:
        ids[int(o)].append(i)
    if i % 200 == 0:
        print(f"  {i}/{len(ds)} 本帧有效 {valid.shape[0]}", flush=True)

L = np.array([len(v) for v in ids.values()]) * 5
print(f"\n目标 {len(L)} 个（每5帧抽样，存活帧数×5）")
print("存活帧数分位 25/50/75/90/100:", np.percentile(L, [25,50,75,90,100]).astype(int).tolist())
print(f"存活 >=20 帧 {(L>=20).sum()} 个；>=50 帧 {(L>=50).sum()} 个")
cnt = np.array(list(per_frame.values()))
print(f"每帧有效标注 中位 {np.median(cnt):.0f} 范围 {cnt.min()}-{cnt.max()}")
for name, lo, hi in [("运动 100-499",100,499), ("静止 800-1099",800,1099)]:
    v = [c for k,c in per_frame.items() if lo<=k<=hi]
    if v: print(f"{name}: 中位 {np.median(v):.0f} 均值 {np.mean(v):.1f} (n={len(v)})")
json.dump(dict(per_frame={str(k):v for k,v in per_frame.items()},
               surv={str(k):v for k,v in ids.items()}), open("/home/ubuntu/gt_surv.json","w"))
print("已存 /home/ubuntu/gt_surv.json")

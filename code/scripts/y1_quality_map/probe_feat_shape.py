# -*- coding: utf-8 -*-
"""1 帧形状探针：确认特征张量布局，避免按错维度切片。"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
s = ds[100]
ego = s["ego"]
for t in ("veh", "rsu", "drone"):
    lst = ego.get(f"processed_lidar_features_{t}_list")
    if not lst:
        print(t, "空")
        continue
    print(f"--- {t}: {len(lst)} 个源")
    for k, v in lst[0].items():
        print("   item", k, tuple(v.shape) if torch.is_tensor(v) else type(v))
    m = ego.get(f"merged_lidar_features_dict_{t}")
    for k, v in m.items():
        print("   merged", k, tuple(v.shape) if torch.is_tensor(v) else type(v))
print("num_veh/rsu/drone:", ego["num_veh"], ego["num_rsu"], ego["num_drone"])

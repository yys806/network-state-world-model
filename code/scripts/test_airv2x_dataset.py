# -*- coding: utf-8 -*-
"""验证 AirV2X 转换后的数据能否被我们的数据集类正确加载。"""
import sys

import numpy as np
import torch

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset

cfg = sys.argv[1]
hypes = yaml_utils.load_yaml(None, argparse_obj=None) if False else None
from easydict import EasyDict
import yaml
with open(cfg, encoding="utf-8") as f:
    hypes = EasyDict(yaml.safe_load(f))

ds = build_dataset(hypes, visualize=False, train=False, mode="test")
print(f"样本数 {len(ds)}")

for i in [0]:
    sample = ds[i]
    print(f"\n=== 样本 {i} ===")
    print("顶层键:", list(sample.keys()))
    ego = sample["ego"]
    print("ego 键:", list(ego.keys()))
    gt = ego.get("object_bbx_center")
    if gt is not None:
        g = np.asarray(gt)
        print(f"GT 框 shape {g.shape}")
        print(f"GT 中心 x[{g[:,0].min():.1f},{g[:,0].max():.1f}] "
              f"y[{g[:,1].min():.1f},{g[:,1].max():.1f}] "
              f"z[{g[:,2].min():.1f},{g[:,2].max():.1f}]")
    mask = ego.get("object_bbx_mask")
    if mask is not None:
        print(f"有效框数 {int(np.asarray(mask).sum())}")
    lidar = ego.get("origin_lidar")
    if lidar is not None:
        L = np.asarray(lidar)
        print(f"ego 原始点云 shape {L.shape}")
    if "cav_num" in sample:
        print("cav_num:", sample["cav_num"])
    for k in sample.keys():
        if k.startswith("cav") and k != "cav_num":
            c = sample[k]
            key = "origin_lidar" if "origin_lidar" in c else None
            n = np.asarray(c[key]).shape if key else "无"
            print(f"  {k}: keys={list(c.keys())[:8]} 点云={n}")
print("\n加载成功")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 开训冒烟测试：只验证「数据能组 batch、模型能前向、显存占用多少」。

跑通三件事：
  1) 用官方 build_dataset 建 val 数据集（纯 LiDAR 补丁已打，无相机 png）
  2) collate 出 batch_size=2 的 batch，检查张量形状
  3) create_model 建 HEAL，搬到 cuda 跑一次前向 + 假标签 loss，报显存峰值

不做训练、不写 checkpoint。
"""
import sys, time, json
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools.train_utils import create_model

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar.yaml"

cfg = yaml_utils.load_yaml(YAML)
cfg["root_dir"] = "/mnt/data/airv2x/train"
cfg["validate_dir"] = "/mnt/data/airv2x/val"
cfg["train"] = False
cfg["train_params"]["batch_size"] = 2

print("=== 1) 建 val 数据集")
t0 = time.time()
val_ds = build_dataset(cfg, visualize=False, train=False)
print(f"  耗时 {time.time()-t0:.1f}s，样本数 {len(val_ds)}")

print("\n=== 2) 取两个样本并 collate")
t0 = time.time()
s0 = val_ds[0]
t1 = time.time()
print(f"  单样本耗时 {t1-t0:.2f}s，键: {list(s0.keys())[:12]}")
batch = val_ds.collate_batch_test([val_ds[0], val_ds[1]])
print(f"  collate 后键: {list(batch.keys())}")
for k in ("processed_lidar", "record_len", "label_dict", "object_bbx_center"):
    if k in batch:
        v = batch[k]
        shp = v.shape if hasattr(v, "shape") else [x.shape if hasattr(x, "shape") else type(x).__name__ for x in v][:4]
        print(f"    {k}: {shp}")

print("\n=== 3) 建模型并前向")
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("  device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
model = create_model(cfg)
n_par = sum(p.numel() for p in model.parameters()) / 1e6
print(f"  参数量 {n_par:.1f} M")
model = model.to(dev)
model.train()

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
out = model(batch)
t1 = time.time()
print(f"  前向耗时 {t1-t0:.2f}s")
if isinstance(out, dict):
    print("  输出键:", list(out.keys())[:10])
loss = 0.0
for v in (out.values() if isinstance(out, dict) else []):
    if torch.is_tensor(v) and v.requires_grad:
        loss = loss + v.float().mean() * 0.0
print("  显存峰值: %.1f GB" % (torch.cuda.max_memory_allocated() / 1024**3))
print("  显存保留: %.1f GB" % (torch.cuda.max_memory_reserved() / 1024**3))
print("\nSMOKE_OK")

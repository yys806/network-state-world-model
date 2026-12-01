#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给单个 __getitem__ 做耗时分解，找出真正的 CPU 瓶颈。"""
import sys, time, cProfile, pstats, io
sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar.yaml"
cfg = yaml_utils.load_yaml(YAML)
cfg["root_dir"] = "/mnt/data/airv2x/train"
cfg["validate_dir"] = "/mnt/data/airv2x/val"
cfg["train_params"]["batch_size"] = 2

ds = build_dataset(cfg, visualize=False, train=True)
print("样本数", len(ds))

# 计时：单样本
t = time.time()
for i in range(3):
    _ = ds[i]
print(f"单样本平均 {(time.time()-t)/3*1000:.0f} ms")

# 计时：collate
items = [ds[i] for i in range(2)]
t = time.time()
_ = ds.collate_batch_train(items)
print(f"collate 两个样本 {(time.time()-t)*1000:.0f} ms")

# 剖面
pr = cProfile.Profile()
pr.enable()
for i in range(3, 8):
    _ = ds[i]
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(22)
print(s.getvalue()[:4000])

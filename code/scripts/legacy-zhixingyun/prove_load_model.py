#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决定性验证：train_stamp.py 用 load_model(dir, model, epoch) 三参数调用，
start_from_best 走默认 True。看它到底加载了哪个 epoch，还是根本没加载。"""
import glob
import sys

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
BASE = "/root/code/opencood/logs"
hypes = yu.load_yaml(YAML)

for n in ("vehicle", "rsu", "drone"):
    d = sorted(glob.glob(f"{BASE}/airv2x_HEAL_{n}_lidar/default__*"))[-1]
    model = train_utils.create_model(hypes)
    before = model.state_dict()["backbone.resnet.layer0.0.conv1.weight"].clone()
    print(f"\n########## {n} 目录 {d}")
    print(f"【调用】load_model(dir, model, 2)   <- 与 train_stamp.py 完全相同的三参数调用")
    ep, model = train_utils.load_model(d, model, 2)
    after = model.state_dict()["backbone.resnet.layer0.0.conv1.weight"]
    changed = not bool((before == after).all())
    print(f"【结果】返回 initial_epoch={ep}；backbone 是否被改动={changed}")
    if not changed:
        print("  🔴 权重没有装进去！")

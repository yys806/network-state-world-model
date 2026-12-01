#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二阶段冒烟测试（纯 CPU，不占 GPU）：
1. 用协同 yaml 建出协同模型
2. 按 train_stamp.py 的顺序（drone -> rsu -> vehicle）把三份单智能体权重装进去
3. 统计 dropout / no-param，判断权重是否真的能装进去
4. 顺便看 load_model 的 start_from_best 是否会忽略显式 epoch
"""
import sys
sys.path.insert(0, "/root/code")
import torch
import opencood.hypes_yaml.yaml_utils as yu
from opencood.tools import train_utils

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
BASE = "/root/code/opencood/logs"
DIRS = {
    "drone": f"{BASE}/airv2x_HEAL_drone_lidar",
    "rsu": f"{BASE}/airv2x_HEAL_rsu_lidar",
    "vehicle": f"{BASE}/airv2x_HEAL_vehicle_lidar",
}

hypes = yu.load_yaml(YAML)
model = train_utils.create_model(hypes)
print("协同模型参数量 %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6))

import glob
for name in ("drone", "rsu", "vehicle"):
    cands = sorted(glob.glob(DIRS[name] + "/default__*"))
    if not cands:
        print(f"{name}: 无目录，跳过")
        continue
    d = cands[-1]
    mine = model.state_dict()
    sd_ = torch.load(f"{d}/net_epoch1.pth", map_location="cpu")
    if isinstance(sd_, dict) and "model_state_dict" in sd_:
        sd_ = sd_["model_state_dict"]
    drop = [k for k in sd_ if k not in mine]
    nop = [k for k in mine if k not in sd_]
    shape_bad = [k for k in sd_ if k in mine and sd_[k].shape != mine[k].shape]
    print(f"\n=== {name} ({d})")
    print(f"  权重大小 {len(sd_)} 个张量；Drop {len(drop)}；No-param {len(nop)}；形状不符 {len(shape_bad)}")
    if drop[:3]:
        print("  Drop 示例:", drop[:3])
    if nop[:3]:
        print("  No-param 示例:", nop[:3])
    # 真正装进去看效果
    model.load_state_dict({k: v for k, v in sd_.items() if k in mine and mine[k].shape == v.shape}, strict=False)
    got = sum(1 for k in sd_ if k in mine)
    print(f"  实际装入 {got}/{len(sd_)} 个张量")

print("\n=== load_model 的 start_from_best 行为检查 ===")
import inspect
src = inspect.getsource(train_utils.load_model)
for i, line in enumerate(src.splitlines()):
    if "start_from_best" in line or "initial_epoch = epoch" in line or "validation_loss.txt" in line:
        print(f"  {i}: {line.strip()}")

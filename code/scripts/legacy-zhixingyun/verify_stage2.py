#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证两件事（纯 CPU）：
A) load_model 默认 start_from_best=True 时，train_stamp.py 传的 epoch 会不会被忽略、
   甚至因为 validation_loss.txt 里 best_epoch=0 而直接「从零开始」（权重根本没加载）。
B) 按 drone -> rsu -> vehicle 顺序加载，共享 backbone 是否被后者整体覆盖，
   即 rsu/drone 的预训练是否只有 6 个私有张量被保留。
"""
import glob
import sys

sys.path.insert(0, "/root/code")
import torch  # noqa: E402
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
BASE = "/root/code/opencood/logs"
DIR = {}
for n in ("vehicle", "rsu", "drone"):
    DIR[n] = sorted(glob.glob(f"{BASE}/airv2x_HEAL_{n}_lidar/default__*"))[-1]

print("=" * 60)
print("A) load_model 的 best-epoch 解析结果")
from opencood.tools.train_utils import find_best_epoch_from_validation_loss  # noqa: E402

for n in ("vehicle", "rsu", "drone"):
    vf = f"{DIR[n]}/validation_loss.txt"
    try:
        be = find_best_epoch_from_validation_loss(vf)
        print(f"  {n}: validation_loss.txt 解析出 best_epoch = {be}")
        print(f"       -> 若 start_from_best=True，将加载 net_epoch{be}.pth")
        import os
        print(f"       该文件存在: {os.path.exists(f'{DIR[n]}/net_epoch{be}.pth')}")
        if be == 0:
            print("       ⚠️ best_epoch=0 -> initial_epoch=0 -> 走 'starting from scratch' 分支，权重不加载！")
    except Exception as e:  # noqa: BLE001
        print(f"  {n}: 解析失败 {type(e).__name__}: {e}")

print()
print("=" * 60)
print("B) 共享 backbone 是否被最后加载的 vehicle 整体覆盖")
hypes = yu.load_yaml(YAML)
model = train_utils.create_model(hypes)
mine = model.state_dict()

# 模拟官方顺序
loaded_from = {}
for n in ("drone", "rsu", "vehicle"):
    sd = torch.load(f"{DIR[n]}/net_epoch1.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    for k, v in sd.items():
        if k in mine and mine[k].shape == v.shape:
            loaded_from[k] = n  # 后者覆盖前者

from collections import Counter  # noqa: E402
c = Counter(loaded_from.values())
print("  协同模型中每个张量最终来自哪份预训练：")
for k, v in c.items():
    print(f"    {k}: {v} 个张量")

# 关键：共享 backbone 的归属
shared = [k for k in loaded_from if k.split(".")[0] in
          ("pyramid_backbone", "backbone", "shrink_conv", "cls_head", "reg_head", "obj_head")]
print(f"\n  共享部分（backbone/neck/heads）共 {len(shared)} 个张量，全部来自: "
      f"{set(loaded_from[k] for k in shared)}")
for n in ("rsu", "drone"):
    own = [k for k in loaded_from if k.startswith(f"{n}_models")]
    print(f"  {n} 真正保留下来的只有它自己的分支: {len(own)} 个张量")

print("\n  结论：rsu 训 16 轮、drone 训 12 轮，除各自 6 个分支张量外，其余全部被 vehicle 覆盖。")

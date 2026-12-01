#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补丁：让 AirV2X 数据集在「不下载相机/深度图」时也能加载。

背景：
  `parse_timestamp_agent`（airv2x_utils.py:164）只在相机/深度文件**存在时**
  才往 info 里塞 "cameras"/"depth" 键。我们把这两类图从解压里排除了（省 85 GB），
  于是 `basedataset.retrieve_base_data` 第 279-287 行读 `["cameras"]` 直接 KeyError。

为什么可以安全跳过：
  我们的任务是纯 LiDAR 的 V2XViT 检测（airv2x_intermediate_v2xvit），
  相机与深度分支不参与检测。给空列表占位即可，不改变任何参与计算的张量。

改动只碰 basedataset.py 的两处读取，不碰 parse 逻辑，不动其他分支。
"""
import io
import re
import sys

PATH = "/root/code/opencood/data_utils/datasets/airv2x/basedataset.py"
MARK = "# [PIJWM-PATCH] 无相机模式"

OLD = '''            data[cav_id]["cameras"] = load_camera_data(
                cav_content[timestamp_key_delay]["cameras"]
            )
            
            data[cav_id]["depth"] = load_camera_data(
                cav_content[timestamp_key_delay]["depth"]
            )'''

NEW = '''            # [PIJWM-PATCH] 无相机模式：不解压 camera/depth 时给空占位，避免 KeyError
            _td = cav_content[timestamp_key_delay]
            data[cav_id]["cameras"] = (
                load_camera_data(_td["cameras"]) if _td.get("cameras") else []
            )
            data[cav_id]["depth"] = (
                load_camera_data(_td["depth"]) if _td.get("depth") else []
            )'''

src = io.open(PATH, encoding="utf-8").read()
if MARK in src:
    print("已经打过补丁，跳过")
    sys.exit(0)
if OLD not in src:
    print("[FATAL] 没找到目标代码块，补丁未应用")
    sys.exit(1)
src = src.replace(OLD, NEW)
io.open(PATH, "w", encoding="utf-8").write(src)
print("补丁已应用")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补丁 2：无相机模式下，`get_item_single_car` 里相机矩阵 reshape 的保护。

上一步把 cameras/depth 置空后，`intermediate_fusion_dataset.py:495` 崩：
    camera_to_lidar_matrix = params["delay_extrinsic"].reshape(N, 4, 4)
N = len(camera_data_list) = 0，而 delay_extrinsic 有 96 个数（6 相机 × 16），
reshape 到 (0,4,4) 直接 ValueError。

改法：N>0 才 reshape，N==0 给空矩阵。后面 `for idx, img in enumerate(camera_data_list)`
在空列表下天然不执行，其余逻辑不受影响。
"""
import io
import sys

PATH = "/root/code/opencood/data_utils/datasets/airv2x/intermediate_fusion_dataset.py"
MARK = "# [PIJWM-PATCH] 无相机模式"

OLD = '''        N = len(camera_data_list)
        camera_to_lidar_matrix = params["delay_extrinsic"].reshape(N, 4, 4)
        camera_intrinsics = params["delay_intrinsic"].reshape(N, 3, 3)'''

NEW = '''        N = len(camera_data_list)
        # [PIJWM-PATCH] 无相机模式：N==0 时 delay_extrinsic 仍有 6*16 个数，reshape 会崩
        if N > 0:
            camera_to_lidar_matrix = params["delay_extrinsic"].reshape(N, 4, 4)
            camera_intrinsics = params["delay_intrinsic"].reshape(N, 3, 3)
        else:
            import numpy as _np
            camera_to_lidar_matrix = _np.zeros((0, 4, 4), dtype=_np.float32)
            camera_intrinsics = _np.zeros((0, 3, 3), dtype=_np.float32)'''

src = io.open(PATH, encoding="utf-8").read()
if MARK in src:
    print("已经打过补丁 2，跳过")
    sys.exit(0)
if OLD not in src:
    print("[FATAL] 没找到目标代码块，补丁 2 未应用")
    sys.exit(1)
src = src.replace(OLD, NEW)
io.open(PATH, "w", encoding="utf-8").write(src)
print("补丁 2 已应用")
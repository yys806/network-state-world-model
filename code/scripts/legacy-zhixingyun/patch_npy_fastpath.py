#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 pcd_utils.pcd_to_np 加 npy 快速路径（优先读同名 .npy，缺失则走原 open3d）。

不改变任何语义：坐标轴修正逻辑在原位，快速路径也照样应用。
"""
import re
from pathlib import Path

P = Path("/root/code/opencood/utils/pcd_utils.py")
src = P.read_text(encoding="utf-8")

MARK = "# PIJWM_NPY_FASTPATH"
if MARK in src:
    print("已经打过补丁，跳过")
    raise SystemExit(0)

anchor = "\n    pcd = o3d.io.read_point_cloud(pcd_file)\n"
assert src.count(anchor) == 1, f"锚点出现 {src.count(anchor)} 次，不敢改"

fast = '''
    # PIJWM_NPY_FASTPATH: 若存在同名 .npy 缓存，直接读，免去 ascii 解析
    if not get_weather:
        _npy = (pcd_file[:-4] + ".npy") if pcd_file.endswith(".pcd") else (pcd_file + ".npy")
        if os.path.exists(_npy):
            _arr = np.load(_npy)
            if correct_coordinate_system:
                _arr = _arr.copy()
                _arr[:, 1] = -_arr[:, 1]
            return np.asarray(_arr, dtype=np.float32)

''' + anchor

src = src.replace(anchor, fast, 1)

if not re.search(r"^import os$", src, re.M):
    src = src.replace("import numpy as np", "import os\nimport numpy as np", 1)

P.write_text(src, encoding="utf-8")
print("[OK] 已插入快速路径")

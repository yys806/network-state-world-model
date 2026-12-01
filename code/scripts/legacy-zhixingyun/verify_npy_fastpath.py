#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 npy 快速路径与原 open3d 读取逐元素一致，并测提速。

参考实现直接用 open3d（不走 pcd_to_np，避免自己验自己）。
"""
import sys, glob, time, random
import numpy as np
import open3d as o3d

sys.path.insert(0, "/root/code")
import opencood.utils.pcd_utils as pcd_utils  # noqa: E402


def reference(path):
    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points)
    inten = np.expand_dims(np.asarray(pcd.colors)[:, 0], -1)
    return np.asarray(np.hstack((xyz, inten)), dtype=np.float32)


files = sorted(glob.glob("/mnt/data/airv2x/val/*/timestamp_*/agent_*/lidar.pcd"))
random.seed(0)
sample = random.sample(files, 5)

print("=== 1) 数值一致性（npy vs open3d 原读）")
all_ok = True
for f in sample:
    ref = reference(f)
    got = pcd_utils.pcd_to_np(f)
    same = (ref.shape == got.shape) and np.array_equal(ref, got)
    all_ok &= same
    print(f"  {f.split('/')[-3]}/{f.split('/')[-2]}: {ref.shape} 完全一致={same}")

print("\n=== 2) 提速（各 20 次）")
f = sample[0]
t = time.time()
for _ in range(20):
    reference(f)
t_ref = (time.time() - t) / 20
t = time.time()
for _ in range(20):
    pcd_utils.pcd_to_np(f)
t_fast = (time.time() - t) / 20
print(f"  open3d {t_ref*1000:.1f} ms/次 → 快速路径 {t_fast*1000:.2f} ms/次，"
      f"提速 {t_ref/max(t_fast,1e-9):.1f} 倍")

print("\nVERIFY_OK" if all_ok else "\nVERIFY_FAIL")

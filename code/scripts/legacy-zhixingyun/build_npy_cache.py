#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 AirV2X 的 ascii PCD 批量转成 npz/npy 缓存。

为什么：训练时 __getitem__ 每个 agent 都要 open3d 解析 ascii 点云，16 核被吃满、
GPU 空转。转成 .npy 后读取是 mmap 级别，CPU 压力降一个量级。

关键：缓存内容必须与 pcd_to_np() 的输出逐字节一致，所以这里直接调用官方函数，
不自己解析（第 4 通道来自打包 rgb 的 R 通道，自己解析必错）。
"""
import os
import sys
import time
import glob
import numpy as np

sys.path.insert(0, "/root/code")
import opencood.utils.pcd_utils as pcd_utils  # noqa

ROOTS = ["/mnt/data/airv2x/train", "/mnt/data/airv2x/val"]


def convert(path):
    out = path[:-4] + ".npy" if path.endswith(".pcd") else path + ".npy"
    if os.path.exists(out):
        return ("skip", 0)
    try:
        arr = pcd_utils.pcd_to_np(path)  # 与训练读的是同一个函数
        np.save(out, np.ascontiguousarray(arr, dtype=np.float32))
        return ("ok", arr.nbytes)
    except Exception as e:                     # noqa
        return ("fail:" + str(e)[:80], 0)


def main():
    t0 = time.time()
    files = []
    for r in ROOTS:
        files += glob.glob(os.path.join(r, "*", "timestamp_*", "agent_*", "lidar.pcd"))
    print(f"待转换 {len(files)} 个 pcd", flush=True)

    from multiprocessing import Pool
    done = bytes_total = fail = skip = 0
    with Pool(16) as pool:
        for i, (status, nb) in enumerate(pool.imap_unordered(convert, files, chunksize=32), 1):
            if status == "ok":
                done += 1
                bytes_total += nb
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                if fail <= 5:
                    print("  FAIL", status, flush=True)
            if i % 2000 == 0:
                print(f"  {i}/{len(files)}  新转 {done}  跳过 {skip}  失败 {fail}  "
                      f"{bytes_total/1024**3:.1f} GB  {time.time()-t0:.0f}s", flush=True)

    print(f"DONE 新转 {done}  跳过 {skip}  失败 {fail}  合计 {bytes_total/1024**3:.2f} GB  "
          f"用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

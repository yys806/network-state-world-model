#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Colab 侧引导脚本：挂 Drive → 校验 → 解包 → 就位

用法（在 Colab 会话里）：
    colab exec -s <会话> -f colab_bootstrap.py

前置：Drive 已通过 `colab drivemount` 挂到 /content/drive（见技能 colab-cli-gpu）。
产出：
    /content/val/2025_05_06_08_16_50/...   解包后的帧
    /content/ckpt/v2xvit/best.pth          从 Drive 复制的权重
"""
import os
import shutil
import subprocess
import time

DRIVE = "/content/drive/MyDrive/PKU/PIJWM/PIJWM-backup"
TAR = f"{DRIVE}/20261207/data/val.tar"
WEIGHTS = f"{DRIVE}/20261207/weights/best.pth"
VAL_OUT = "/content/val"
CKPT_OUT = "/content/ckpt/v2xvit"
EXPECT_BYTES = 26145945600


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def main():
    # 0. 挂载检查
    if not os.path.exists("/content/drive/MyDrive"):
        raise SystemExit("Drive 未挂载：先在 PTY 里跑 colab drivemount 并完成授权")
    if not os.path.exists(TAR):
        raise SystemExit(f"找不到 {TAR}")

    sz = os.path.getsize(TAR)
    print(f"val.tar {sz} 字节", flush=True)
    if sz != EXPECT_BYTES:
        raise SystemExit(f"大小不符：期望 {EXPECT_BYTES}")

    with open(TAR, "rb") as f:
        head = f.read(512)
    if head[257:262] != b"ustar":
        raise SystemExit("tar 头校验失败，文件可能损坏")
    print("tar 头校验通过", flush=True)

    # 1. 磁盘余量
    out = sh("df -B1 /content | tail -1").stdout.split()
    avail = int(out[3])
    print(f"/content 可用 {avail/1e9:.1f} GB", flush=True)
    if avail < 60e9:
        raise SystemExit("本地盘不足 60 GB，先清理")

    # 2. 解包（分段时间戳目录，便于断点续）
    os.makedirs(VAL_OUT, exist_ok=True)
    if os.path.exists(f"{VAL_OUT}/2025_05_06_08_16_50"):
        print("已解包，跳过", flush=True)
    else:
        t0 = time.time()
        r = sh(f"tar -xf {TAR} -C /content")     # 解出 /content/val/...
        print("tar -xf 用时", round(time.time() - t0, 1), "s", flush=True)
        if r.returncode != 0:
            print("tar stderr:", r.stderr[-500:], flush=True)

    n = sum(len(files) for _, _, files in os.walk(VAL_OUT))
    print(f"解包后文件数 {n}", flush=True)

    # 3. 权重
    os.makedirs(CKPT_OUT, exist_ok=True)
    if os.path.exists(WEIGHTS):
        shutil.copyfile(WEIGHTS, f"{CKPT_OUT}/best.pth")
        print("权重就位", os.path.getsize(f"{CKPT_OUT}/best.pth"), "字节", flush=True)
    else:
        print("⚠️ Drive 上没有 best.pth，需另行上传", flush=True)

    print("完成：数据在 /content/val，权重在 /content/ckpt/v2xvit/best.pth", flush=True)


if __name__ == "__main__":
    main()

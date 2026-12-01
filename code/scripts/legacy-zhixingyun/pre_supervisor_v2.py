#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在目标轮次到达后停掉单智能体训练 —— 但必须等权重真的写完才动手。

为什么要换掉旧版：旧版每 120 秒查一次 `net_epochN.pth` 是否存在，一存在就 SIGTERM。
而 torch.save 是**直接往目标路径写**，文件在写完之前就已经存在（大小从 0 慢慢长到 66 MB）。
一旦轮询正好落在写盘的那一两秒里，就会杀掉训练进程、留下一个被截断的权重，
后续验收加载必然失败，整晚白费。所以这里必须「存在 + 大小稳定 10 秒 + 大小合理」三条件齐了才停。

只负责路侧（车 10 / 无人机 12 已经停掉了），TARGET 仍写全，已停的会立刻跳过。
"""
import datetime
import glob
import os
import re
import signal
import subprocess
import sys
import time

CKPT = "/root/ckpt"
LOG = os.path.join(CKPT, "pre_supervisor.log")
LOCK = os.path.join(CKPT, "pre_supervisor.lock")
TARGET = {"vehicle": 10, "rsu": 16, "drone": 12}
MIN_SIZE = 55 * 1024 * 1024      # 权重约 66 MB，低于 55 MB 视为没写完
STABLE_SEC = 10                  # 连续 10 秒大小不变才算写完


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def newest_dir(name):
    dirs = sorted(glob.glob(f"/root/code/opencood/logs/airv2x_HEAL_{name}_lidar/default__*"))
    return dirs[-1] if dirs else None


def ckpt_ready(name, target):
    """目标轮次权重存在、大小合理、且连续 STABLE_SEC 秒没有变化。"""
    d = newest_dir(name)
    if not d:
        return False, None
    p = os.path.join(d, f"net_epoch{target}.pth")
    if not os.path.exists(p):
        return False, None
    s1 = os.path.getsize(p)
    if s1 < MIN_SIZE:
        return False, f"{os.path.basename(p)} 只有 {s1} B，还在写"
    time.sleep(STABLE_SEC)
    s2 = os.path.getsize(p)
    if s2 != s1:
        return False, f"{os.path.basename(p)} 仍在增长 {s1}->{s2}"
    return True, f"{os.path.basename(p)} 已写完 {s2} B"


def max_epoch(name):
    d = newest_dir(name)
    if not d:
        return -1
    nums = []
    for p in glob.glob(os.path.join(d, "net_epoch*.pth")):
        m = re.search(r"net_epoch(\d+)\.pth", os.path.basename(p))
        if m:
            nums.append(int(m.group(1)))
    return max(nums) if nums else -1


def procs(name):
    r = subprocess.run(["pgrep", "-f", f"airv2x_HEAL_{name}_lidar.yaml"],
                       capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]


def single_instance():
    if os.path.exists(LOCK):
        try:
            old = int(open(LOCK).read().strip())
            os.kill(old, 0)
            log(f"已有 supervisor 在跑（pid {old}），本实例退出")
            return False
        except (ValueError, ProcessLookupError, OSError):
            try:
                os.remove(LOCK)
            except OSError:
                pass
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        log("锁被并发实例抢到，本实例退出")
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def main():
    if not single_instance():
        return
    log("supervisor v2 start（等权重写完再停）")
    stopped = set()
    while len(stopped) < len(TARGET):
        for name, target in TARGET.items():
            if name in stopped:
                continue
            if max_epoch(name) >= target:
                ok, why = ckpt_ready(name, target)
                if not ok:
                    log(f"{name}: 到达 {target} 轮但{why}，等写完再停")
                    continue
                ps = procs(name)
                log(f"{name}: {why} -> 停训练（{len(ps)} 个进程）")
                for pid in ps:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                stopped.add(name)
            else:
                # 进程已经自己退了（正常结束或崩溃）也记为已处理，别无限等
                if not procs(name) and max_epoch(name) >= target - 1:
                    log(f"{name}: 进程已不在（最大轮次 {max_epoch(name)}），标记完成")
                    stopped.add(name)
        time.sleep(20)
    log("supervisor done: all three reached target")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback
        log("supervisor v2 自身异常：\n" + traceback.format_exc()[-1200:])

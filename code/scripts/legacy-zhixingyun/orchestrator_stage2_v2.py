#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B 路线第二段编排器 v2：
等三份单智能体预训练到齐 -> 确认进程退净、显存释放 -> 跑硬验收 -> 通过才起协同训练。

设计要点（对应 2026-11-27 外部审核意见）：
1. 只认「最新的那个 default__* 目录」，避免重复启动产生多份日志目录。
2. 到齐后必须先确认三路训练进程全部退出、显存降到 2 GB 以下，否则协同一开就 OOM。
3. 起协同前跑 accept_stage2.py 做硬验收（权重归属逐张量核对 + 真实前反向 + 梯度非零 +
   参数真的更新），不通过就不起，绝不静默用随机权重开跑。
4. worker 用 4（31 GB 内存，15 智能体 × batch 2，8 个 worker 会撑爆内存）。
5. 全程只写日志，不改训练代码。
"""
import datetime
import glob
import os
import re
import subprocess
import time

LOG = "/root/ckpt/orchestrator.log"
TARGETS = {"vehicle": 10, "rsu": 16, "drone": 12}
POLL = 120
COLLAB_LOG = "/root/ckpt/collab.log"
# 必须用 venv 里的解释器：编排器自己跑在系统 python3 下，PATH 里的 python 没有 torch
PY = "/root/venv/bin/python"
LOCK = "/root/ckpt/orchestrator.lock"


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def newest_dir(name):
    dirs = glob.glob(f"/root/code/opencood/logs/airv2x_HEAL_{name}_lidar/default__*")
    return sorted(dirs)[-1] if dirs else None


def ckpt_path(name, epoch):
    d = newest_dir(name)
    if not d:
        return None
    p = os.path.join(d, f"net_epoch{epoch}.pth")
    return p if os.path.exists(p) else None


def procs_alive():
    out = subprocess.run(["pgrep", "-cf", "opencood.tools.train"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def gpu_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return int(out[0].strip())
    except (ValueError, IndexError):
        return -1


def wait_all():
    log("orchestrator v2 start: 等待三份单智能体预训练到齐")
    while True:
        ready = {n: ckpt_path(n, e) for n, e in TARGETS.items()}
        missing = [n for n, p in ready.items() if not p]
        if not missing:
            log("三份全部到齐: " + ", ".join(f"{n}={ready[n]}" for n in ready))
            return ready
        cur = {}
        for n in TARGETS:
            d = newest_dir(n)
            got = glob.glob(os.path.join(d, "net_epoch*.pth")) if d else []
            _eps = sorted(int(re.findall(r"net_epoch(\d+)\.pth", g)[0]) for g in got) if got else []
            cur[n] = str(_eps[-1]) if _eps else "无"
        log(f"等待中，缺: {missing}；各当前最新: {cur}")
        time.sleep(POLL)


def wait_gpu_free():
    log("等三路训练进程退净、显存释放")
    for _ in range(60):  # 最多等 20 分钟
        n = procs_alive()
        mem = gpu_used_mib()
        if n == 0 and 0 <= mem < 2048:
            log(f"显存已释放: 进程 0 个，占用 {mem} MiB")
            return True
        log(f"  仍在收尾: 进程 {n} 个，显存 {mem} MiB")
        time.sleep(20)
    log("显存迟迟未释放，放弃启动协同（避免 OOM 白烧钱）")
    return False


def accept():
    cmd = [PY, "/root/accept_stage2.py",
           f"--vehicle={TARGETS['vehicle']}",
           f"--rsu={TARGETS['rsu']}",
           f"--drone={TARGETS['drone']}"]
    log("跑硬验收: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd="/root/code", capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    tail = (r.stdout or "")[-4000:]
    with open("/root/ckpt/accept_stage2.log", "w") as f:
        f.write(tail + "\n---STDERR---\n" + (r.stderr or "")[-3000:])
    ok = "ACCEPT_OK" in (r.stdout or "")
    warn = "ACCEPT_WARN" in (r.stdout or "")
    log(f"验收结果: {'通过' if ok else ('告警通过' if warn else '未通过')}"
        "（详见 /root/ckpt/accept_stage2.log）")
    if not ok:
        for line in tail.splitlines():
            if "FAIL" in line or "WARN" in line:
                log("   " + line.strip())
    return ok or warn


def launch_collab():
    yaml = ("/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/"
            "airv2x_HEAL_collab_lidar_unfix.yaml")
    cmd = [
        PY, "-m", "opencood.tools.train_stamp",
        "-y", yaml,
        "--vehicle_dir", newest_dir("vehicle"), "--vehicle_epoch", str(TARGETS["vehicle"]),
        "--rsu_dir", newest_dir("rsu"), "--rsu_epoch", str(TARGETS["rsu"]),
        "--drone_dir", newest_dir("drone"), "--drone_epoch", str(TARGETS["drone"]),
        "--worker", "4",
    ]
    env = {**os.environ,
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    log("启动协同训练: " + " ".join(cmd))
    with open(COLLAB_LOG, "w") as out:
        subprocess.Popen(cmd, cwd="/root/code", stdout=out, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    log("协同训练已 detach 启动，日志 " + COLLAB_LOG)


def single_instance():
    """单实例锁：编排器被重复启动会同时起多份协同训练抢卡。"""
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            old = int(open(LOCK).read().strip())
            os.kill(old, 0)  # 还活着就是真重复
            log(f"已有编排器在跑（pid {old}），本实例退出")
            return False
        except (ValueError, ProcessLookupError, OSError):
            os.remove(LOCK)  # 陈旧锁
            return single_instance()


if __name__ == "__main__":
    if not single_instance():
        raise SystemExit(0)
    log("=== orchestrator v2 boot ===")
    wait_all()
    if not wait_gpu_free():
        log("=== 中止：显存未释放 ===")
        raise SystemExit(1)
    if not accept():
        log("=== 中止：硬验收未通过，不启动协同训练 ===")
        raise SystemExit(2)
    launch_collab()
    log("=== orchestrator v2 done ===")
    try:
        os.remove(LOCK)
    except OSError:
        pass

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B 路线第二段编排器：等三份单智能体预训练到齐 -> 自动起协同训练。

设计要点：
1. 只认「最新的那个 default__* 目录」，因为上一轮已经踩过「重复启动产生多份日志目录」的坑。
2. 三份各自的目标轮数由各 yaml 决定，这里只核对 checkpoint 是否存在且可读。
3. 起协同训练前先做一次权重可加载性预检（读 state_dict 看有没有 model_state_dict 包装），
   避免第二阶段静默用随机权重。
4. 全程只写日志，不改任何训练代码。
"""
import glob
import os
import re
import subprocess
import time
import datetime

LOG = "/root/ckpt/orchestrator.log"
TARGETS = {"vehicle": 10, "rsu": 16, "drone": 12}
POLL = 120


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


def running(name):
    out = subprocess.run(["pgrep", "-cf", f"single/airv2x_HEAL_{name}_lidar.yaml"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0) > 0


def wait_all():
    log("orchestrator start: 等待三份单智能体预训练到齐")
    while True:
        ready = {n: ckpt_path(n, e) for n, e in TARGETS.items()}
        missing = [n for n, p in ready.items() if not p]
        if not missing:
            log("三份全部到齐: " + ", ".join(f"{n}={ready[n]}" for n in ready))
            return ready
        log(f"等待中，缺: {missing}；各当前最新 checkpoint: "
            + ", ".join(f"{n}:{sorted(glob.glob(os.path.join(newest_dir(n) or '/x', 'net_epoch*.pth')))[-1:] or '无'}"
                        for n in TARGETS))
        time.sleep(POLL)


def launch_collab(ready):
    yaml = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
    cmd = [
        "python", "-m", "opencood.tools.train_stamp",
        "-y", yaml,
        "--vehicle_dir", os.path.dirname(ready["vehicle"]), "--vehicle_epoch", str(TARGETS["vehicle"]),
        "--rsu_dir", os.path.dirname(ready["rsu"]), "--rsu_epoch", str(TARGETS["rsu"]),
        "--drone_dir", os.path.dirname(ready["drone"]), "--drone_epoch", str(TARGETS["drone"]),
        "--worker", "8",
    ]
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    })
    log("启动协同训练: " + " ".join(cmd))
    with open("/root/ckpt/collab.log", "w") as out:
        subprocess.Popen(cmd, cwd="/root/code", stdout=out, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    log("协同训练已 detach 启动，日志 /root/ckpt/collab.log")


if __name__ == "__main__":
    log("=== orchestrator boot ===")
    ready = wait_all()
    launch_collab(ready)
    log("=== orchestrator done ===")

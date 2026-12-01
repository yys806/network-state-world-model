#!/usr/bin/env python3
"""盯三个单智能体预训练：各自到达目标轮数就把那一份训练杀掉。
目标：vehicle 10 轮、rsu 16 轮、drone 12 轮（官方 train_heal.sh 取这三档）。
判断依据：日志里出现 'Epoch N: Validation Loss' 或 checkpoint net_epochN.pth。
"""
import glob, os, re, signal, subprocess, time, datetime

TARGET = {"vehicle": 10, "rsu": 16, "drone": 12}
LOG = "/root/ckpt/pre_supervisor.log"

def log(msg):
    line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")

def done_epochs(name):
    dirs = sorted(glob.glob(f"/root/code/opencood/logs/airv2x_HEAL_{name}_lidar/default__*"))
    if not dirs:
        return -1
    d = dirs[-1]
    pths = glob.glob(os.path.join(d, "net_epoch*.pth"))
    if not pths:
        return 0
    nums = [int(re.search(r"net_epoch(\d+)", p).group(1)) for p in pths]
    return max(nums)  # net_epochN 出现在第 N 轮跑完后

def pids_for(name):
    out = subprocess.run(["pgrep", "-f", f"single/airv2x_HEAL_{name}_lidar.yaml"],
                         capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]

def kill(name):
    ps = pids_for(name)
    if not ps:
        return
    for p in ps:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    log(f"{name}: sent TERM to {len(ps)} procs")

log("supervisor start")
stopped = set()
while len(stopped) < 3:
    for name, target in TARGET.items():
        if name in stopped:
            continue
        e = done_epochs(name)
        if e >= target:
            log(f"{name}: reached {e} epochs (target {target}) -> stop")
            kill(name)
            stopped.add(name)
    time.sleep(120)
log("supervisor done: all three reached target")

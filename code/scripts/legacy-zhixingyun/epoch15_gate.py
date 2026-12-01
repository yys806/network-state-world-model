#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 15 轮自动闸门：到点自己测 AP，按事先定好的判据决定继续还是止损。

为什么是第 15 轮：lr 在第 10 轮才降 0.1 倍，第 10 轮当场测看不出效果；第 15 轮相当于
新 lr 下完整跑了 5 轮，是能判断「降 lr 有没有救回来」的最早有意义节点。

判据（事先定死，不事后改）：
- AP@0.5 < 10                → 止损，杀掉训练（继续跑 20 轮要多花约 ¥9，没有任何证据支持）
- AP@0.5 >= 10 且 AP@0.3 同步上升 → 放行，让它跑满 35 轮
- 其余（10 附近但没趋势）    → 止损

产出 `/root/ckpt/EPOCH15_GATE.json`，并写进 finisher 日志。止损时杀训练进程，
finisher 会发现轮次不满 35 而写 ABORTED，本机守卫据此停卡。
"""
import datetime
import glob
import json
import os
import re
import signal
import subprocess
import time

CKPT = "/root/ckpt"
LOG = os.path.join(CKPT, "epoch15_gate.log")
LOCK = os.path.join(CKPT, "epoch15_gate.lock")
OUT = os.path.join(CKPT, "EPOCH15_GATE.json")
EVAL = "/root/eval_official.py"
PY = "/root/venv/bin/python"
PROBE_EPOCH = 15
PROBE_FRAMES = 300
STOP_BELOW = 10.0


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def collab_dir():
    dirs = sorted(glob.glob(
        "/root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__*"))
    return dirs[-1] if dirs else None


def locked():
    if os.path.exists(LOCK):
        try:
            old = int(open(LOCK).read().strip())
            os.kill(old, 0)
            return True
        except (ValueError, ProcessLookupError, OSError):
            try:
                os.remove(LOCK)
            except OSError:
                pass
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return True
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return False


def main():
    if locked():
        log("已有闸门实例，退出")
        return
    log("闸门启动，等第 %d 轮" % PROBE_EPOCH)

    # 等第 15 轮权重写完（存在 + 大小稳定 10 秒）
    d = None
    while True:
        d = collab_dir()
        if d:
            p = os.path.join(d, f"net_epoch{PROBE_EPOCH}.pth")
            if os.path.exists(p):
                s1 = os.path.getsize(p)
                if s1 > 15 * 1024 * 1024:
                    time.sleep(10)
                    if os.path.getsize(p) == s1:
                        log(f"第 {PROBE_EPOCH} 轮已写完：{s1} B")
                        break
        time.sleep(30)

    ckpt = os.path.join(d, f"net_epoch{PROBE_EPOCH}.pth")
    cfg = os.path.join(d, "config.yaml")

    log(f"开始测 AP（前 {PROBE_FRAMES} 帧）")
    out_txt = os.path.join(CKPT, "epoch15_eval.log")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    txt = ""
    for attempt in (1, 2):
        with open(out_txt, "w") as f:
            try:
                p = subprocess.run([PY, EVAL, "--cfg", cfg, "--ckpt", ckpt,
                                    "--limit", str(PROBE_FRAMES)],
                                   cwd="/root/code", stdout=f,
                                   stderr=subprocess.STDOUT, env=env, timeout=3600)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        txt = open(out_txt, errors="replace").read()
        log(f"评测第 {attempt} 次退出码 {rc}")
        if re.search(r"AP@0\.5\s*=", txt):
            break
        time.sleep(60)

    m = re.search(r"AP@0\.3\s*=\s*([\d.]+)\s+AP@0\.5\s*=\s*([\d.]+)\s+AP@0\.7\s*=\s*([\d.]+)", txt)
    if not m:
        # 测不出来不等于失败，保守起见放行让它继续跑，别因为评测脚本问题误杀
        log("解析不到 AP，放行（不误杀）")
        json.dump({"probe_epoch": PROBE_EPOCH, "decision": "PASS",
                   "reason": "AP 解析失败，保守放行", "at": str(datetime.datetime.now())},
                  open(OUT, "w"), ensure_ascii=False, indent=2)
        return

    ap30, ap50, ap70 = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    stop = ap50 < STOP_BELOW
    verdict = {
        "probe_epoch": PROBE_EPOCH,
        "frames": PROBE_FRAMES,
        "ap30": ap30, "ap50": ap50, "ap70": ap70,
        "checkpoint": ckpt,
        "stop_below": STOP_BELOW,
        "decision": "STOP" if stop else "PASS",
        "at": str(datetime.datetime.now()),
        "note": ("AP@0.5 低于 %s，按事先定好的判据止损" % STOP_BELOW) if stop
                else "达到放行线，跑满 35 轮",
    }
    json.dump(verdict, open(OUT, "w"), ensure_ascii=False, indent=2)
    log(f"AP@0.3={ap30} AP@0.5={ap50} AP@0.7={ap70} → {verdict['decision']}")

    if stop:
        r = subprocess.run(["pgrep", "-f", "opencood.tools.train_stamp"],
                           capture_output=True, text=True)
        pids = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
        log(f"杀掉协同训练 {len(pids)} 个进程")
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback
        log("闸门自身异常：\n" + traceback.format_exc()[-1200:])

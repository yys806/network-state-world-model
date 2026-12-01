#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 云端收尾：等协同训练结束 → 判定成败 → 成功就打 AP → 落 JSON。

研究者睡觉期间无人值守，所以这里只做确定性判断，不做任何需要人拍板的选择：
- 协同跑满目标轮次 → 对【最后一轮】跑 eval_official.py（固定最后一轮，不按 val 挑 checkpoint）
- 协同中途崩 / 轮次没到就没了 / 编排器验收未通过 → 写 ABORTED，不跑评测

产出（本机 cron 读这些文件决定要不要关机）：
  /root/ckpt/FINAL_AP.json     成功：三阈值 AP + 用的哪轮 checkpoint
  /root/ckpt/ABORTED           失败：里面写原因
  /root/ckpt/finisher.log      过程日志
"""
import datetime
import glob
import json
import os
import re
import subprocess
import time

CKPT = "/root/ckpt"
FINAL = os.path.join(CKPT, "FINAL_AP.json")
ABORTED = os.path.join(CKPT, "ABORTED")
LOG = os.path.join(CKPT, "finisher.log")
LOCK = os.path.join(CKPT, "finisher.lock")
ORCH_LOG = os.path.join(CKPT, "orchestrator.log")
COLLAB_LOG = os.path.join(CKPT, "collab.log")
EVAL = "/root/eval_official.py"
PY = "/root/venv/bin/python"
COLLAB_YAML = ("/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/"
               "airv2x_HEAL_collab_lidar_unfix.yaml")
TARGET_EPOCH = 35
PRETRAIN = ("vehicle", "rsu", "drone")


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def newest_dir(name):
    dirs = sorted(glob.glob(f"/root/code/opencood/logs/airv2x_HEAL_{name}_lidar/default__*"))
    return dirs[-1] if dirs else None


def epochs_in(d):
    """轮次必须转整数再排序：字符串排序会把 9 排在 12 后面。"""
    out = []
    for p in glob.glob(os.path.join(d, "net_epoch*.pth")):
        m = re.findall(r"net_epoch(\d+)\.pth", os.path.basename(p))
        if m:
            out.append(int(m[0]))
    return sorted(out)


def n_train_procs():
    r = subprocess.run(["pgrep", "-cf", "opencood.tools.train"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip() or 0)
    except ValueError:
        return 0


def orch_aborted():
    """编排器在验收未通过/显存没释放时会打印「中止」，那就不必再等。"""
    if not os.path.exists(ORCH_LOG):
        return False
    return "中止" in open(ORCH_LOG, errors="replace").read()


def single_instance():
    if os.path.exists(LOCK):
        try:
            old = int(open(LOCK).read().strip())
            os.kill(old, 0)
            log(f"已有 finisher 在跑（pid {old}），本实例退出")
            return False
        except (ValueError, ProcessLookupError, OSError):
            try:
                os.remove(LOCK)
            except OSError:
                pass
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        # 两份同时启动时的竞态：抢不到锁就安静退出，绝不能写 ABORTED 把整晚判死
        log("锁被并发实例抢到，本实例退出")
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def write_abort(reason):
    with open(ABORTED, "w") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {reason}\n")
    log(f"ABORTED: {reason}")


def collab_is_running():
    """协同真的起来了：最新协同目录必须晚于本轮预训练目录，且训练进程在。"""
    d = newest_dir("collab")
    if not d:
        return False
    pres = [newest_dir(n) for n in PRETRAIN]
    pres = [p for p in pres if p]
    if pres and os.path.basename(d) < os.path.basename(max(pres)):
        return False  # 上午那些废弃的协同目录
    if n_train_procs() == 0:
        return False
    return os.path.exists(COLLAB_LOG) and os.path.getsize(COLLAB_LOG) > 0


def main():
    if not single_instance():
        return
    for p in (FINAL, ABORTED):
        if os.path.exists(p):
            os.remove(p)
    log("=== finisher boot ===")

    # 1. 等协同训练启动（最多 3 小时；期间编排器中止就立刻放弃）
    t0 = time.time()
    while time.time() - t0 < 3 * 3600:
        if collab_is_running():
            break
        if orch_aborted():
            write_abort("编排器已中止（多半是硬验收未通过或显存没释放），不启动评测")
            return
        time.sleep(30)
    else:
        write_abort("3 小时内等不到协同训练启动")
        return
    log("协同训练已启动，开始看守")

    # 2. 看守：进程在就等；进程全退就进入判定
    while True:
        time.sleep(60)
        if n_train_procs() > 0:
            continue
        time.sleep(90)          # 留时间让最后一批文件落盘
        if n_train_procs() > 0:  # 又起来了（比如重启）
            continue
        break
    log("训练进程已全部退出")

    # 3. 判定成败
    d = newest_dir("collab")
    if not d:
        write_abort("找不到协同训练目录")
        return
    eps = epochs_in(d)
    if not eps:
        write_abort(f"协同目录 {os.path.basename(d)} 里没有任何 checkpoint")
        return
    log(f"最新协同目录 {os.path.basename(d)}，轮次 {eps[0]}..{eps[-1]}")
    if eps[-1] < TARGET_EPOCH:
        write_abort(f"协同只跑到第 {eps[-1]} 轮（目标 {TARGET_EPOCH}）就停了，不跑评测")
        return

    ckpt = os.path.join(d, f"net_epoch{TARGET_EPOCH}.pth")
    if not os.path.exists(ckpt):
        write_abort(f"第 {TARGET_EPOCH} 轮权重不存在：{ckpt}")
        return

    # 4. 打 AP：固定最后一轮，不按 val 挑
    cfg = os.path.join(d, "config.yaml")
    if not os.path.exists(cfg):
        cfg = COLLAB_YAML

    # 别读半写文件：等这份 checkpoint 落盘满 60 秒再评测
    for _ in range(30):
        if time.time() - os.path.getmtime(ckpt) > 60:
            break
        time.sleep(10)
    if os.path.getsize(ckpt) < 15 * 1024 * 1024:
        write_abort(f"第 {TARGET_EPOCH} 轮权重大小异常（{os.path.getsize(ckpt)} B），可能没写完")
        return

    log(f"开始评测：ckpt={ckpt} cfg={cfg}")
    out_txt = os.path.join(CKPT, "final_eval.log")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    txt = ""
    for attempt in (1, 2):        # 有界重试，绝不无限重启
        log(f"评测第 {attempt} 次尝试")
        with open(out_txt, "w") as f:
            try:
                p = subprocess.run([PY, EVAL, "--cfg", cfg, "--ckpt", ckpt],
                                   cwd="/root/code", stdout=f, stderr=subprocess.STDOUT,
                                   env=env, timeout=3600)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -9
                f.write("\n[finisher] 评测超时 1 小时，已终止\n")
        txt = open(out_txt, errors="replace").read()
        log(f"评测退出码 {rc}")
        if re.search(r"AP@0\.5\s*=", txt):
            break
        if attempt == 1:
            time.sleep(60)

    m = re.search(r"AP@0\.3\s*=\s*([\d.]+)\s+AP@0\.5\s*=\s*([\d.]+)\s+AP@0\.7\s*=\s*([\d.]+)", txt)
    if not m:
        write_abort("评测跑完但没解析到 AP，详见 /root/ckpt/final_eval.log")
        return

    result = {
        "ap30": float(m.group(1)), "ap50": float(m.group(2)), "ap70": float(m.group(3)),
        "checkpoint": ckpt,
        "epoch": TARGET_EPOCH,
        "rule": "固定最后一轮，未按验证集挑选",
        "val_scene": "2025_05_06_08_16_50",
        "frames": 1223,
        "finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    with open(FINAL, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"完成：AP@0.3={result['ap30']} AP@0.5={result['ap50']} AP@0.7={result['ap70']}")
    log("=== finisher done ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback
        log("finisher 自身异常：\n" + traceback.format_exc()[-1500:])
        write_abort("finisher 脚本自身异常，详见 finisher.log")

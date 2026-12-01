#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二阶段开跑前的一次性改动：
1. 协同 yaml：epoches 50 -> 35（过完 [10,25] 两次降 LR，末段还有 10 轮）；
   eval_freq 2 -> 10（50 轮验证 25 次约 2-3 h ≈ ¥6-8，改成 4 次）。
2. train_stamp.py 的 prefetch_factor 4 -> 2（31 GB 内存，15 智能体 × batch 2 防 OOM）。
3. 全部改动留 .bak_pijwm 备份。
"""
import re

Y = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
T = "/root/code/opencood/tools/train_stamp.py"

# ---------- 1. 协同 yaml ----------
s = open(Y, encoding="utf-8").read()
open(Y + ".bak_pijwm", "w", encoding="utf-8").write(s)

s, n1 = re.subn(r"^(\s*epoches:\s*)50\s*$", r"\g<1>35", s, flags=re.M)
s, n2 = re.subn(r"^(\s*eval_freq:\s*)2\s*$", r"\g<1>10", s, flags=re.M)
print(f"[yaml] epoches 50->35 命中 {n1} 处；eval_freq 2->10 命中 {n2} 处")
assert n1 == 1 and n2 == 1, "yaml 改动数量不对，停下来人工核对"
open(Y, "w", encoding="utf-8").write(s)

# ---------- 2. prefetch_factor ----------
t = open(T, encoding="utf-8").read()
open(T + ".bak_pijwm2", "w", encoding="utf-8").write(t)
t, n3 = re.subn(r"prefetch_factor=4", "prefetch_factor=2", t)
print(f"[train_stamp] prefetch_factor 4->2 命中 {n3} 处")
open(T, "w", encoding="utf-8").write(t)

# ---------- 3. 复核 ----------
print("\n=== 复核结果 ===")
for line in open(Y, encoding="utf-8"):
    if re.match(r"\s*(epoches|eval_freq|save_freq|batch_size):", line):
        print("  yaml:", line.rstrip())
for i, line in enumerate(open(T, encoding="utf-8"), 1):
    if "prefetch_factor" in line or "start_from_best=False" in line:
        print(f"  train_stamp.py:{i}: {line.strip()}")

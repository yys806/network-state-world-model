#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修 train_stamp.py 三个致命问题：
1. load_model 用三参数调用 → start_from_best 默认 True → 走 validation_loss.txt 分支
   → best_epoch 解析成 0 → "No checkpoint found, starting from scratch" → 权重一个都没装。
   修法：显式传 start_from_best=False，强制按 --*_epoch 指定的轮次加载。
2. 训练完自动 os.system("python opencood/tools/inference.py ...") —— 会占卡跑推理、
   且 fusion_method 默认 intermediate 未必对，属于白烧钱，禁用。
3. 打印最终加载校验摘要，便于人眼确认三份权重真进去了。
"""
import re

P = "/root/code/opencood/tools/train_stamp.py"
src = open(P, encoding="utf-8").read()
orig = src

# ---- 修 1: load_model 三处加 start_from_best=False ----
src, n1 = re.subn(
    r"train_utils\.load_model\((opt\.(?:drone|rsu|vehicle)_dir, model, opt\.\w+_epoch)\)",
    r"train_utils.load_model(\1, start_from_best=False)",
    src,
)
print(f"[Fix1] load_model 调用改写 {n1} 处（应为 3）")
assert n1 == 3, f"只改到 {n1} 处，需人工核对"

# ---- 修 2: 禁用训完自动 inference ----
src, n2 = re.subn(r"^\s*run_test\s*=\s*True\s*$", "    run_test = False  # [PIJWM] 禁用自动推理，避免训练结束后占卡空烧", src, flags=re.M)
print(f"[Fix2] run_test=True -> False，改写 {n2} 处")

# ---- 修 3: 在三个加载块之后加一行校验摘要 ----
anchor = "# record lowest validation loss checkpoint."
if anchor in src:
    inject = (
        'print("[PIJWM] 预训练权重加载完成（drone/rsu/vehicle 顺序，vehicle 最后）")\n'
        "    # [PIJWM] 共享 backbone 归属校验：确认到底哪些张量来自哪份预训练\n"
        "    print('[PIJWM] 若上面出现 \"No checkpoint found\" 或 \"Drop parameter\"，说明权重没装上')\n"
        + anchor
    )
    src = src.replace(anchor, inject, 1)
    print("[Fix3] 已注入加载校验摘要")
else:
    print("[Fix3] 跳过：找不到锚点")

open(P + ".bak_pijwm", "w", encoding="utf-8").write(orig)
open(P, "w", encoding="utf-8").write(src)
print(f"备份: {P}.bak_pijwm")
print("完成。改动行数:", len(src.splitlines()) - len(orig.splitlines()))
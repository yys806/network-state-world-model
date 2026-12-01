#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修 train.py 的第三个 resume bug：给了 --model_dir 时 saved_path 从未赋值，
后续 `writer = SummaryWriter(saved_path)` 直接 UnboundLocalError。"""
from pathlib import Path

P = Path("/root/code/opencood/tools/train.py")
src = P.read_text(encoding="utf-8")

if "PIJWM_RESUME_FIX" in src:
    print("已修过，跳过")
    raise SystemExit(0)

old = """    if opt.model_dir:
        init_epoch, model = train_utils.load_saved_model(opt.model_dir, model)"""
new = """    if opt.model_dir:
        # PIJWM_RESUME_FIX: 续训时 saved_path 原本从未赋值，写 summary 会崩
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(opt.model_dir, model)"""

assert src.count(old) == 1, "锚点不唯一"
P.write_text(src.replace(old, new, 1), encoding="utf-8")
print("[OK] saved_path 已补")

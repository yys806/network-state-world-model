#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_stamp.py 走的是 train_utils.load_model，而不是 load_saved_model。
1.7.5 修的两个 bug 只打在 load_saved_model 上，load_model 里同样的坑还在：

1) torch.load 出来的若是 train.py 写的包装字典（含 model_state_dict/epoch 等），
   直接把顶层键当参数名 → 全部打 "Drop parameter"，最终 load_state_dict 静默失败，
   等于用随机权重做协同训练，两阶段预训练白做。
2) start_from_best=True 时优先读 validation_loss.txt 挑 best epoch。预训练目录里
   那个文件是给协同训练用的，单智能体不一定有；没有就走 findLastCheckpoint。

本补丁只做 1)，并加一行显式打印便于验收。
"""
from pathlib import Path

P = Path("/root/code/opencood/tools/train_utils.py")
src = P.read_text(encoding="utf-8")

if "PIJWM_LOAD_MODEL_UNWRAP" in src:
    print("已修过，跳过")
    raise SystemExit(0)

old = '        state_dict_ = torch.load(model_path, map_location="cuda:0")'

new = (
    '        state_dict_ = torch.load(model_path, map_location="cuda:0")\n'
    '        # PIJWM_LOAD_MODEL_UNWRAP: train.py 存的是包装字典，必须先取出 model_state_dict\n'
    '        if isinstance(state_dict_, dict) and "model_state_dict" in state_dict_:\n'
    '            state_dict_ = state_dict_["model_state_dict"]\n'
    '            print("[PIJWM] load_model: 已从包装字典取出 model_state_dict")'
)

assert src.count(old) == 1, f"锚点不唯一，找到 {src.count(old)} 处"
src = src.replace(old, new, 1)
P.write_text(src, encoding="utf-8")
print("[OK] load_model 已加解包补丁")

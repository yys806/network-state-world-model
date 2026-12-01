#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修 train_utils.load_saved_model 的两个官方 bug：

1) findLastCheckpoint 在 file_list 非空时从未给 initial_epoch_ 赋值 → UnboundLocalError。
2) torch.load 出来的若是 train.py 写的包装字典（含 model_state_dict 等），
   直接把顶层键当参数名 → 全部参数打 "No param" 并回退随机初始化，resume 等于从头。

每处改动都保留原行为分支，只补缺失与解包。
"""
from pathlib import Path

P = Path("/root/code/opencood/tools/train_utils.py")
src = P.read_text(encoding="utf-8")

if "PIJWM_RESUME_FIX" in src:
    print("已修过，跳过")
    raise SystemExit(0)

old_find = '''        file_list = glob.glob(os.path.join(save_dir, "*epoch*.pth"))
        if file_list:
            epochs_exist = []
            for file_ in file_list:
                result = re.findall(".*epoch(.*).pth.*", file_)
                epochs_exist.append(int(result[0]))
        else:
            initial_epoch_ = 0
        return initial_epoch_'''

new_find = '''        file_list = glob.glob(os.path.join(save_dir, "*epoch*.pth"))
        # PIJWM_RESUME_FIX: 原实现在 file_list 非空时漏给 initial_epoch_ 赋值
        epochs_exist = []
        for file_ in file_list:
            result = re.findall(r"net_epoch(\\d+)\\.pth", os.path.basename(file_))
            if result:
                epochs_exist.append(int(result[0]))
        initial_epoch_ = max(epochs_exist) if epochs_exist else 0
        return initial_epoch_'''

assert src.count(old_find) == 1, "找最新 checkpoint 的锚点不唯一"
src = src.replace(old_find, new_find, 1)

old_load = '''        state_dict = {}
        # convert data_parallal to model
        for k in state_dict_:'''
new_load = '''        # PIJWM_RESUME_FIX: train.py 存的是包装字典，必须先取出 model_state_dict
        if isinstance(state_dict_, dict) and "model_state_dict" in state_dict_:
            state_dict_ = state_dict_["model_state_dict"]
            print("resume: 已从包装字典取出 model_state_dict")
        state_dict = {}
        # convert data_parallal to model
        for k in state_dict_:'''
assert src.count(old_load) == 1, "加载段锚点不唯一"
src = src.replace(old_load, new_load, 1)

P.write_text(src, encoding="utf-8")
print("[OK] 两处已修")

# -*- coding: utf-8 -*-
"""给 /home/ubuntu/v2xvit_age_v6.py 加只读探针：记录注意力掩码张量与形状（幂等）。

改前备份 .bak_s7verify；若已存在旧的 mask_rows 探针，先从备份恢复再加新探针。
"""
import os
import shutil

P = "/home/ubuntu/v2xvit_age_v6.py"
BAK = P + ".bak_s7verify"
if os.path.exists(BAK):
    shutil.copy(BAK, P)  # 从干净备份恢复
s = open(P, encoding="utf-8").read()
old = "            com_mask = com_mask * k\n"
new = old + (
    "            try:\n"
    "                _STATE[\"mask_shape\"] = tuple(com_mask.shape)\n"
    "                _STATE[\"mask_tensor\"] = com_mask.float().detach().cpu()\n"
    "            except Exception:\n"
    "                pass\n"
)
assert old in s, "anchor not found"
if not os.path.exists(BAK):
    shutil.copy(P, BAK)
open(P, "w", encoding="utf-8").write(s.replace(old, new, 1))
print("patched: com_mask kept for probe")

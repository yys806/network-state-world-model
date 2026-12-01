#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查三份单智能体权重的键名前缀分布，判断按 drone->rsu->vehicle 顺序加载时会不会互相覆盖。"""
import glob
import sys
from collections import Counter

sys.path.insert(0, "/root/code")
import torch  # noqa: E402

BASE = "/root/code/opencood/logs"
for name in ("vehicle", "rsu", "drone"):
    d = sorted(glob.glob(f"{BASE}/airv2x_HEAL_{name}_lidar/default__*"))[-1]
    sd = torch.load(f"{d}/net_epoch1.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    pre = Counter(k.split(".")[0] for k in sd)
    print(f"=== {name}: {len(sd)} 张量")
    for k, v in pre.most_common():
        print(f"    {k}: {v}")

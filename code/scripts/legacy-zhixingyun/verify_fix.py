#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证修复后权重真的装进去了（用已存在的 epoch 2 做验证）。"""
import glob
import sys

sys.path.insert(0, "/root/code")
import torch  # noqa: E402

_orig_load = torch.load


def _cpu_load(*a, **kw):
    kw["map_location"] = "cpu"
    return _orig_load(*a, **kw)


torch.load = _cpu_load

import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar_unfix.yaml"
BASE = "/root/code/opencood/logs"
hypes = yu.load_yaml(YAML)
KEY = "backbone.resnet.layer0.0.conv1.weight"

for n in ("vehicle", "rsu", "drone"):
    d = sorted(glob.glob(f"{BASE}/airv2x_HEAL_{n}_lidar/default__*"))[-1]
    model = train_utils.create_model(hypes)
    before = model.state_dict()[KEY].clone()
    print(f"\n########## {n}")
    ep, model = train_utils.load_model(d, model, 2, start_from_best=False)
    after = model.state_dict()[KEY]
    changed = not bool((before == after).all())
    print(f"【修复后】返回 epoch={ep}；backbone 是否被改动={changed}")
    own = [k for k in model.state_dict() if k.startswith(f"{n}_models")]
    print(f"  该模态专属分支 {len(own)} 个张量")
    print("  ✅ 权重已装入" if changed else "  🔴 仍未装入")

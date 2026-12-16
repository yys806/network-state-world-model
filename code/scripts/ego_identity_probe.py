# -*- coding: utf-8 -*-
"""0.6.5 ego 身份核查：验证模式下 ego 到底是车、RSU 还是无人机？

背景：
  basedataset.py 第 540-548 行 shuffle_ego():
      训练：random.choice(ego_type_idx)   ← 按 ego_type 挑
      验证：first = list(scenario_database[sid].keys())[0]   ← 直接取第一个，不检查类型！
  如果第一个 agent 是 RSU，那么验证时的 "ego" 就是 RSU，而不是车。

本脚本只打印：ego 的 agent_id、agent_type、以及每帧可选 agent 的类型构成。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import types

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

print("配置 ego_type =", hypes.get("model", {}).get("args", {}).get("ego_type", "<未设置>"))

ds = build_dataset(hypes, visualize=False, train=False)
print(f"共 {len(ds.scenario_database)} 个场景\n")

for sid, scen in ds.scenario_database.items():
    keys = list(scen.keys())
    print(f"场景 {sid}：{len(keys)} 个 agent")
    ego_found = []
    for i, k in enumerate(keys):
        types_ = set()
        is_ego = False
        for ts_key, ts_val in scen[k].items():
            if isinstance(ts_val, dict):
                if "agent_type" in ts_val:
                    types_.add(ts_val["agent_type"])
                if ts_val.get("ego"):
                    is_ego = True
        if is_ego:
            ego_found.append((k, sorted(types_)))
        if i < 14:
            print(f"   [{i:>2}] {k}  类型={sorted(types_)}  ego标记={is_ego}")
    print()
    print(f"  >>> 被标记为 ego 的: {ego_found}")

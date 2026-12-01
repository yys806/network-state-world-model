#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断 HEAL checkpoint 为何预测 0 框：看原始分数分布与后处理阈值。"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402

CFG = "/root/ckpt/heal5/config.yaml"
CKPT = "/root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__2026_11_27_13_01_03/net_epoch5.pth"

cfg = yu.load_yaml(CFG)
cfg["root_dir"] = "/mnt/data/airv2x/train"
cfg["validate_dir"] = "/mnt/data/airv2x/val"

print("后处理阈值:")
pp = cfg.get("postprocess", {})
print("  score_threshold:", pp.get("score_threshold"), " max_num:", pp.get("max_num"))
print("  single_threshold:", pp.get("single_threshold"), " anchor_args:", bool(cfg.get("anchor_args")))

ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
model = create_model(cfg).to(dev).eval()

sd = torch.load(CKPT, map_location="cpu")
if "model_state_dict" in sd:
    sd = sd["model_state_dict"]
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)

for i in range(3):
    batch = ds.collate_batch_test([ds[i]])
    eg = batch["ego"]
    def to_dev(d):
        o = {}
        for k, v in d.items():
            if torch.is_tensor(v):
                o[k] = v.to(dev)
            elif isinstance(v, dict):
                o[k] = to_dev(v)
            elif isinstance(v, list) and v and torch.is_tensor(v[0]):
                o[k] = [x.to(dev) for x in v]
            else:
                o[k] = v
        return o
    eg = to_dev(eg)
    with torch.no_grad():
        out = model(eg)
    print(f"\n帧 {i}: 输出键 {list(out.keys())}")
    for k, v in out.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape {tuple(v.shape)} dtype {v.dtype} "
                  f"min {v.min().item():.4f} max {v.max().item():.4f}")
        elif isinstance(v, (list, tuple)):
            print(f"  {k}: {type(v).__name__}[{len(v)}]")
    # 分类头 sigmoid 分布
    if "psm" in out and torch.is_tensor(out["psm"]):
        p = torch.sigmoid(out["psm"]).float()
        print(f"  分类 sigmoid: >0.2 的 {(p > 0.2).sum().item()} 个, >0.05 的 {(p > 0.05).sum().item()}, "
              f"最大 {p.max().item():.4f}")
    res = ds.post_process(batch, {"ego": out})
    pb = res[0]
    print(f"  后处理后框数: {0 if pb is None else len(pb)}")

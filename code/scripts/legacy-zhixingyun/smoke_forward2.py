#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 开训冒烟测试 v2：数据能组 batch、模型能前向反向、单任务显存峰值。

用 train 模式数据集 + collate_batch_train（bs=2），跑一次前向 + 反向（假 loss），
测出单任务真实显存占用，用于决定 48 GB 上并行几个任务。
"""
import sys, time
import torch

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools.train_utils import create_model

YAML = "/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/airv2x_HEAL_collab_lidar.yaml"
BS = 2

cfg = yaml_utils.load_yaml(YAML)
cfg["root_dir"] = "/mnt/data/airv2x/train"
cfg["validate_dir"] = "/mnt/data/airv2x/val"
cfg["train_params"]["batch_size"] = BS

print("=== 1) 建 train 数据集")
t0 = time.time()
ds = build_dataset(cfg, visualize=False, train=True)
print(f"  耗时 {time.time()-t0:.1f}s，样本数 {len(ds)}")

print(f"\n=== 2) 取 {BS} 个样本并 collate")
t0 = time.time()
batch = ds.collate_batch_train([ds[i] for i in range(BS)])
print(f"  耗时 {time.time()-t0:.2f}s")
for k, v in batch.items():
    if torch.is_tensor(v):
        print(f"    {k}: {tuple(v.shape)} {v.dtype}")
    elif isinstance(v, list):
        print(f"    {k}: list[{len(v)}]")
    else:
        print(f"    {k}: {type(v).__name__}")

print("\n=== 3) 建模型、前向、反向")
print("  batch 顶层键:", list(batch.keys()))
print("  ego 子键:", list(batch["ego"].keys())[:24])
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("  device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
model = create_model(cfg)
print(f"  参数量 {sum(p.numel() for p in model.parameters())/1e6:.1f} M")
model = model.to(dev).train()

def to_dev(d):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        elif isinstance(v, list):
            out[k] = [to_dev(x) if isinstance(x, dict) else x for x in v]
        elif isinstance(v, dict):
            out[k] = to_dev(v)
        else:
            out[k] = v
    return out

batch_gpu = to_dev(batch)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
out = model(batch_gpu["ego"])
torch.cuda.synchronize()
t_fwd = time.time() - t0
print(f"  前向 {t_fwd:.2f}s，输出类型 {type(out).__name__}")
if isinstance(out, dict):
    print("  输出键:", list(out.keys()))

# 假 loss：把所有需要梯度的输出求和反向，只为测显存与反向耗时
loss = None
if isinstance(out, dict):
    for v in out.values():
        if torch.is_tensor(v) and v.requires_grad and v.is_floating_point():
            term = v.float().mean()
            loss = term if loss is None else loss + term
elif torch.is_tensor(out) and out.requires_grad:
    loss = out.float().mean()
if loss is None:
    print("  [警告] 没找到可反传输出，只测前向显存")
else:
    t0 = time.time()
    loss.backward()
    torch.cuda.synchronize()
    print(f"  反向 {time.time()-t0:.2f}s")

print("  显存峰值(已分配): %.2f GB / %.2f GB" % (
    torch.cuda.max_memory_allocated()/1024**3, torch.cuda.get_device_properties(0).total_memory/1024**3))
print("  显存峰值(含缓存): %.2f GB" % (torch.cuda.max_memory_reserved()/1024**3))
print("\nSMOKE_OK")

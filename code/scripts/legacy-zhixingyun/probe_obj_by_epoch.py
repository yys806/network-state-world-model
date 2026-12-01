#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比不同 epoch 的 obj(目标性) 分支分布，判断是收敛还是塌陷。"""
import sys
import torch

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402

CFG = "/root/ckpt/heal5/config.yaml"
DIR = "/root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__2026_11_27_13_01_03"


def to_dev(d, dev):
    o = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            o[k] = v.to(dev)
        elif isinstance(v, dict):
            o[k] = to_dev(v, dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            o[k] = [x.to(dev) for x in v]
        else:
            o[k] = v
    return o


cfg = yu.load_yaml(CFG)
cfg["root_dir"] = "/mnt/data/airv2x/train"
cfg["validate_dir"] = "/mnt/data/airv2x/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")

# 固定同一帧做对比
batch = ds.collate_batch_test([ds[0]])
batch["ego"] = to_dev(batch["ego"], dev)

model = create_model(cfg).to(dev).eval()
print("epoch | obj_max | obj>0.2 个数 | obj>0.5 个数 | psm_max | 后处理框数")
for ep in (1, 3, 5):
    sd = torch.load(f"{DIR}/net_epoch{ep}.pth", map_location="cpu")
    if "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    with torch.no_grad():
        out = model(batch["ego"])
    obj = torch.sigmoid(out["obj"].permute(0, 2, 3, 1).contiguous()).reshape(-1)
    psm = torch.sigmoid(out["psm"]).reshape(-1)
    res = ds.post_process(batch, {"ego": out})
    nb = 0 if res[0] is None else len(res[0])
    print(f"{ep:5d} | {obj.max().item():.4f} | {int((obj>0.2).sum())} | {int((obj>0.5).sum())} | "
          f"{psm.max().item():.4f} | {nb}")

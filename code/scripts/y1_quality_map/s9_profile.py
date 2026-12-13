# -*- coding: utf-8 -*-
"""微基准：拆开 fusion_net 与 heads 的耗时，判断优化点。"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402
import opencood.models.airv2x_v2xvit as AV  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
model = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
BM.install()
_cap = {}
_rg = AV.regroup
def rg(*a, **k):
    f, m = _rg(*a, **k); _cap["mask"] = m; return f, m
AV.regroup = rg

raw = ds[40]
batch = ds.collate_batch_test([raw])
def to_dev(d):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k2: to_dev(v2) for k2, v2 in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v2) for v2 in d]
    return d
batch["ego"] = to_dev(batch["ego"])
ego = batch["ego"]

with torch.inference_mode():
    t = time.time(); model(ego); t_full = time.time() - t
    x = BM.last_feat().detach().clone()
    mask = _cap["mask"].clone()
    scm = ego["spatial_correction_matrix"].clone()
    L, H, W = x.shape[1], x.shape[2], x.shape[3]
    keep = torch.ones((1, L, H, W), device=dev)
    BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()

    for tag, keep_on in (("fp16-nomask", False),):
        ts = []
        for _ in range(4):
            BM.clear_blocks(); BM.clear_quant()
            if keep_on:
                BM.set_quant(tau=0.10, bits=8); BM.set_blocks(keep)
            t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                fused = model.fusion_net(x, mask, scm)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        BM.clear_blocks(); BM.clear_quant()
        print(f"fusion_net[{tag}] 中位 {np.median(ts):.3f}s")

    fr = fused.permute(0, 3, 1, 2).contiguous()
    ts = []
    for _ in range(4):
        t = time.time()
        psm = model.cls_head(fr); rm = model.reg_head(fr); obj = model.obj_head(fr)
        torch.cuda.synchronize(); ts.append(time.time() - t)
    print(f"heads 中位 {np.median(ts):.3f}s")
    print(f"完整 forward {t_full:.3f}s  (fusion {fr.shape}, x {tuple(x.shape)})")

    out = {"psm": psm, "rm": rm, "obj": obj}
    ts = []
    for _ in range(3):
        t = time.time()
        res = ds.post_process(batch, {"ego": out})
        torch.cuda.synchronize(); ts.append(time.time() - t)
    print(f"post_process 中位 {np.median(ts):.3f}s  检出 {0 if res[0] is None else len(res[0])}")

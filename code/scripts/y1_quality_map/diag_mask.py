# -*- coding: utf-8 -*-
"""诊断：块掩码到底盖不盖自车
三种掩码：全 1 / 全 0 / 只留能量前 80 块，看 AP 与检出数
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24
cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

idx = 400
b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)

def run(keep_blk=None):
    with torch.no_grad():
        if keep_blk is None:
            BM.clear_blocks()
        else:
            L, nbh, nbw = keep_blk.shape
            Hf, Wf = 100, 352
            kg = torch.from_numpy(keep_blk.astype(np.float32)).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = m(b["ego"])
        BM.clear_blocks()
    pc = ds.post_process(b, {"ego": out})
    np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    a = np_of(pc[0]).reshape(-1)
    nb = 0 if a.size % 24 != 0 else a.size // 24
    return nb, np_of(pc[1]).reshape(-1)[:5]

nb0, sc0 = run(None)
print(f"RESULT 不掩码: 框 {nb0}, 前5分数 {np.round(sc0,3).tolist()}")

L, nbh, nbw = 7, 5, 15
ones = np.ones((L, nbh, nbw), np.float32)
nb1, sc1 = run(ones)
print(f"RESULT 全1掩码: 框 {nb1}, 前5分数 {np.round(sc1,3).tolist()}")

zeros = np.zeros((L, nbh, nbw), np.float32)
nb2, sc2 = run(zeros)
print(f"RESULT 全0掩码: 框 {nb2}, 前5分数 {np.round(sc2,3).tolist()}")

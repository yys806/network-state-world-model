# -*- coding: utf-8 -*-
"""诊断 2：四种掩码下的框数与分数（查 EGO_ONLY 为什么 0.00）"""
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
L, nbh, nbw = 7, 5, 15
Hf, Wf = 100, 352

def run(name, keep_blk):
    with torch.no_grad():
        if keep_blk is None:
            BM.clear_blocks()
        else:
            kg = torch.from_numpy(keep_blk.astype(np.float32)).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = m(b["ego"])
        BM.clear_blocks()
    pc = ds.post_process(b, {"ego": out})
    np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    a = np.atleast_1d(np_of(pc[0]).reshape(-1))
    nb = 0 if a.size % 24 else a.size // 24
    sc = np.atleast_1d(np_of(pc[1]).reshape(-1)).astype(object)
    sc = np.array([float(x) if x is not None else np.nan for x in sc], dtype=float)
    gtn = np.atleast_1d(np_of(pc[4]).reshape(-1)).size // 24
    print(f"RESULT {name}: 框 {nb}  最高分 {np.round(np.sort(sc)[::-1][:3],3).tolist()}  GT {gtn}")

ones = np.ones((L, nbh, nbw), np.float32)
zeros = np.zeros((L, nbh, nbw), np.float32)
ego_only = np.zeros((L, nbh, nbw), np.float32); ego_only[0] = 1.0
no_ego = np.ones((L, nbh, nbw), np.float32); no_ego[0] = 0.0

run("不掩码", None)
run("全1", ones)
run("全0", zeros)
run("只留自车", ego_only)
run("只掩自车", no_ego)

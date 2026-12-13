# -*- coding: utf-8 -*-
"""基准：300–399 全传 AP（不掩码）"""
import sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils import eval_utils
import v2xvit_blockmask_v4 as BM

lo, hi = 300, 399
cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

st = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
t0 = time.time()
np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
for idx in range(lo, hi + 1):
    b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
    with torch.no_grad():
        BM.clear_blocks(); BM.clear_quant()
        out = m(b["ego"])
    pc = ds.post_process(b, {"ego": out})
    for th in (0.3, 0.5, 0.7):
        eval_utils.caluclate_tp_fp(torch.from_numpy(np_of(pc[0]).reshape(-1,8,3)),
                                   torch.from_numpy(np_of(pc[1]).reshape(-1)),
                                   torch.from_numpy(np_of(pc[4]).reshape(-1,8,3)), st, th)
    if (idx - lo) % 20 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

res = eval_utils.eval_final_results(st, tempfile.mkdtemp())
vals = [v for v in (res if isinstance(res, (tuple, list)) else [res]) if isinstance(v, (int, float))]
print("RESULT 全传 300-399:", [round(v*100, 2) for v in vals[:9]])

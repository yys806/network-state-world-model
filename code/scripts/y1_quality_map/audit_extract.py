# -*- coding: utf-8 -*-
"""1.2.1 审计前置：抽出每帧每块的字节与能量（只跑前向，不算质量）"""
import argparse, json, sys, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24
ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="400:499")
ap.add_argument("--out", default="/home/ubuntu/blocks.json")
a = ap.parse_args()
lo, hi = [int(x) for x in a.frames.split(":")]

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

out = []
t0 = time.time()
for idx in range(lo, hi + 1):
    b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
    with torch.no_grad():
        BM.clear_blocks(); BM.clear_quant()
        m(b["ego"]); feat = BM.last_feat()
    L = feat.shape[1]
    core = feat[0, :, :, :, :-3]
    ph = (CELLS - core.shape[1] % CELLS) % CELLS
    pw = (CELLS - core.shape[2] % CELLS) % CELLS
    x = torch.nn.functional.pad(core, (0, 0, 0, pw, 0, ph))
    nbh, nbw = (core.shape[1]+ph)//CELLS, (core.shape[2]+pw)//CELLS
    blk = x.view(L, nbh, CELLS, nbw, CELLS, -1).permute(0, 1, 3, 2, 4, 5)
    en = blk.float().pow(2).sum(dim=(3, 4, 5)).sqrt().cpu().numpy()
    sizes, energies = [], []
    for l in range(1, L):
        for i in range(nbh):
            for j in range(nbw):
                sizes.append(int(BM.block_bytes(blk[l, i, j], tau=0.10, header_bytes=8, bits=8)))
                energies.append(float(en[l, i, j]))
    out.append(dict(frame=idx, sizes=sizes, energies=energies))
    if (idx - lo) % 20 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} 块{len(sizes)} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

json.dump(dict(rows=out), open(a.out, "w"))
print(f"完成 {len(out)} 帧 → {a.out}", flush=True)

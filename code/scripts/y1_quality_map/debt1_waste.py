# -*- coding: utf-8 -*-
"""债1：不避槽策略（硬塞）跑 5 帧，验证真数据里浪费 > 0"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM
from ledger_stub import Token, DeliveryLedger, ChannelStub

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

def split_blocks(feat, cells=CELLS):
    B, L, H, W, C = feat.shape
    ph = (cells - H % cells) % cells; pw = (cells - W % cells) % cells
    x = torch.nn.functional.pad(feat, (0, 0, 0, pw, 0, ph))
    nbh, nbw = (H + ph) // cells, (W + pw) // cells
    return x.view(B, L, nbh, cells, nbw, cells, C).permute(0, 1, 2, 4, 3, 5, 6), nbh, nbw

print("帧  协同块  到手  用字节  浪费字节  半截块")
for idx in range(300, 305):
    b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
    with torch.no_grad():
        m(b["ego"])
        feat = BM.last_feat()
    blk, nbh, nbw = split_blocks(feat)
    L = feat.shape[1]
    core = blk[..., :-3]
    sizes = np.zeros((L, nbh, nbw), np.int64)
    for l in range(1, L):
        for i in range(nbh):
            for j in range(nbw):
                sizes[l, i, j] = BM.block_bytes(core[0, l, i, j], tau=0.10, header_bytes=8, bits=8)
    energy = core[0].float().pow(2).sum(dim=(3, 4, 5)).sqrt().cpu().numpy()
    flat = [(l, i, j, int(sizes[l, i, j])) for l in range(1, L) for i in range(nbh) for j in range(nbw)]
    flat.sort(key=lambda t: -float(energy[t[0], t[1], t[2]]))
    toks = [Token(tid=k, nbytes=s) for k, (_, _, _, s) in enumerate(flat)]
    led = DeliveryLedger(toks, budget_bytes=20480, slots=8, channel=ChannelStub(capacity_bits=25000))
    # 硬塞：不看装不装得完，按顺序一直发（账本会允许半截）
    res = led.run(lambda slot, st: [t.tid for t in toks])
    print(f"{idx}  {len(flat):5d}  {len(res.delivered):4d}  {res.used_bytes:7d}  {res.wasted_bits//8:8d}  {len(res.partial):4d}")

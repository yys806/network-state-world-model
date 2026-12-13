# -*- coding: utf-8 -*-
"""1.2.2 收尾：20 kB 三臂同口径（能量 / 密度 / 限块≤3125B），存 raw 供本地 bootstrap"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; B = 20480; CAP_BLK = 3125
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

raws, counts = [], []
t0 = time.time()
np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))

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
    en = blk.float().pow(2).sum(dim=(3,4,5)).sqrt().cpu().numpy()
    cells = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
    sz = {c: BM.block_bytes(blk[c], tau=0.10, header_bytes=HDR, bits=8) for c in cells}
    arms = {
        "energy": (lambda c: en[c], None),
        "density": (lambda c: en[c] / (sz[c] + HDR), None),
        "smallblk": (lambda c: en[c], CAP_BLK),
    }
    for name, (keyf, cap) in arms.items():
        order = sorted(cells, key=lambda c: -keyf(c))
        sel, used = [], 0
        for c in order:
            if cap is not None and sz[c] > cap: continue
            if used + sz[c] <= B:
                sel.append(c); used += sz[c]
        keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
        selset = set(sel)
        for c in cells:
            if c not in selset: keep[c] = 0.0
        kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(b["ego"]); BM.clear_blocks()
        pc = ds.post_process(b, {"ego": out})
        raws.append(dict(frame=idx, arm=name, box=np_of(pc[0]), score=np_of(pc[1]), gt=np_of(pc[4])))
        counts.append(dict(frame=idx, arm=name, n=len(sel), nonempty=sum(1 for c in sel if sz[c] > HDR), used=used))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws, counts=counts), open("/home/ubuntu/ap3_20k.pkl", "wb"))
import collections
for arm in ("energy", "density", "smallblk"):
    c = [x for x in counts if x["arm"] == arm]
    print(f"{arm}: 平均块数 {np.mean([x['n'] for x in c]):.1f}，非空 {np.mean([x['nonempty'] for x in c]):.1f}，用字节 {np.mean([x['used'] for x in c]):.0f}", flush=True)
print("完成", flush=True)

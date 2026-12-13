# -*- coding: utf-8 -*-
"""1.3.6 20 kB 预算下块大小-块数联合扫描"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; B = 20480
lo, hi = 300, 349

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

ARMS = {
    "cap512":  ("le", 512,  None),
    "cap1k":   ("le", 1024, None),
    "cap2k":   ("le", 2048, None),
    "cap3k":   ("le", 3125, None),
    "cap6k":   ("le", 6000, None),
    "dens":    ("dens", None, None),
    "band512": ("band", 512, 1024),
    "band1k":  ("band", 1024, 2048),
    "band2k":  ("band", 2048, 4096),
}

raws = []; t0 = time.time()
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
    allc = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
    sz = {c: BM.block_bytes(blk[c], tau=0.10, header_bytes=HDR, bits=8) for c in allc}

    for name, (mode, a, bb) in ARMS.items():
        if mode == "le":
            pool = [c for c in allc if sz[c] <= a]
            key = lambda c: -en[c]
        elif mode == "dens":
            pool = [c for c in allc if sz[c] <= B]
            key = lambda c: -en[c]/(sz[c]+HDR)
        else:
            pool = [c for c in allc if a < sz[c] <= bb]
            key = lambda c: -en[c]
        sel, used = [], 0
        for c in sorted(pool, key=key):
            if used + sz[c] <= B:
                sel.append(c); used += sz[c]
        keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
        ks = set(sel)
        for c in allc:
            if c not in ks: keep[c] = 0.0
        kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.clear_quant(); BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(b["ego"]); BM.clear_blocks()
        pc = ds.post_process(b, {"ego": out})
        lay = np.zeros(7)
        for c in sel: lay[c[0]] += 1
        raws.append(dict(frame=idx, arm=name, box=np_of(pc[0]), score=np_of(pc[1]), gt=np_of(pc[4]),
                         n=len(sel), used=used, lay=lay.tolist()))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws), open("/home/ubuntu/budgetsweep.pkl", "wb"))
for name in ARMS:
    rs=[r for r in raws if r["arm"]==name]
    lay=np.mean([r["lay"] for r in rs],axis=0)
    print(f"{name}: 块数 {np.mean([r['n'] for r in rs]):5.1f} 字节 {np.mean([r['used'] for r in rs]):6.0f} 层{np.round(lay[1:]/max(lay.sum(),1),2)}", flush=True)
print("完成", flush=True)

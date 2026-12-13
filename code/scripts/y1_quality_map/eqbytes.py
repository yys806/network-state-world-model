# -*- coding: utf-8 -*-
"""1.3.5 等字节控制：互补性 vs 字节数"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; K = 9
CAP_S, CAP_B = 3500, 6000
BUDGET = 52565          # 与 U_big 等字节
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

    poolS = [c for c in allc if sz[c] <= CAP_S]
    poolB = [c for c in allc if sz[c] <= CAP_B]

    def fill(pool, budget):
        sel, used = [], 0
        for c in sorted(pool, key=lambda c: -en[c]):
            if used + sz[c] <= budget:
                sel.append(c); used += sz[c]
        return sel, used

    # A: 小块前 9（基线，不等字节）
    A = sorted(poolS, key=lambda c: -en[c])[:K]
    # B: 小块装满到等字节
    Bsel, Bus = fill(poolS, BUDGET)
    # C: P ∪ Q（原并集），再补到等字节
    P = sorted(poolS, key=lambda c: -en[c])[:K]
    Q = sorted(poolB, key=lambda c: -en[c])[:K]
    Csel = list(dict.fromkeys(P + Q))
    usedC = sum(sz[c] for c in Csel)
    for c in sorted([x for x in poolB if x not in set(Csel)], key=lambda c: -en[c]):
        if usedC + sz[c] <= BUDGET: Csel.append(c); usedC += sz[c]
    # D: 大池装满到等字节
    Dsel, Dus = fill(poolB, BUDGET)

    for name, sel, used in (("A", A, sum(sz[c] for c in A)), ("B", Bsel, Bus), ("C", Csel, usedC), ("D", Dsel, Dus)):
        keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
        ks = set(sel)
        for c in allc:
            if c not in ks: keep[c] = 0.0
        kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.clear_quant(); BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(b["ego"]); BM.clear_blocks()
        pc = ds.post_process(b, {"ego": out})
        raws.append(dict(frame=idx, arm=name, box=np_of(pc[0]), score=np_of(pc[1]), gt=np_of(pc[4]),
                         n=len(sel), used=used))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws), open("/home/ubuntu/eqbytes.pkl", "wb"))
for a in ("A","B","C","D"):
    rs=[r for r in raws if r["arm"]==a]
    print(f"{a}: 块数 {np.mean([r['n'] for r in rs]):.1f} 字节 {np.mean([r['used'] for r in rs]):.0f}", flush=True)
print("完成", flush=True)

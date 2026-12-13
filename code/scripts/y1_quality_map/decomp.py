# -*- coding: utf-8 -*-
"""1.3.7 拆解 -2.6：挤出效应 vs 填缝效应（Gemini 设计）"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; B = 20480; CAP = 3125; K = 9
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
    pool = [c for c in allc if sz[c] <= CAP]
    ordered = sorted(pool, key=lambda c: -en[c])

    S9 = ordered[:K]                                  # 1.2.9 的做法（不管预算）
    S43, used43 = [], 0                               # 1.3.6 的做法（装不下就跳过）
    for c in ordered:
        if used43 + sz[c] <= B: S43.append(c); used43 += sz[c]
    A = [c for c in S9 if c in set(S43)]              # 交集
    S9stop, used9s = [], 0                            # 遇超即停
    for c in ordered[:K]:
        if used9s + sz[c] <= B: S9stop.append(c); used9s += sz[c]
        else: break
    extra = [c for c in S43 if c not in set(S9)]
    S9plus = S9 + extra                               # S9 再补填缝块（超预算，仅诊断）

    for name, sel in (("S9", S9), ("A", A), ("S43", S43), ("S9stop", S9stop), ("S9plus", S9plus)):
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
                         n=len(sel), used=sum(sz[c] for c in sel),
                         mean_sz=float(np.mean([sz[c] for c in sel])) if sel else 0.0))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws), open("/home/ubuntu/decomp.pkl", "wb"))
for a in ("S9","A","S43","S9stop","S9plus"):
    rs=[r for r in raws if r["arm"]==a]
    print(f"{a:7s} 块数 {np.mean([r['n'] for r in rs]):5.1f} 字节 {np.mean([r['used'] for r in rs]):6.0f} 均块 {np.mean([r['mean_sz'] for r in rs]):6.0f}", flush=True)
print("完成", flush=True)

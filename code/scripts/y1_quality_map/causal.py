# -*- coding: utf-8 -*-
"""1.2.5 因果闭环：分散 vs 聚拢（锁 9 块，同段 300-359）"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; CAP = 3125; N = 9
lo, hi = 300, 359

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

def nms_pick(cands, en, k, dmin=2):
    """按能量降序，但新块与已选块至少隔 dmin 格"""
    picked = []
    for c in sorted(cands, key=lambda c: -en[c]):
        if all(max(abs(c[1]-p[1]), abs(c[2]-p[2])) >= dmin for p in picked):
            picked.append(c)
        if len(picked) == k: break
    for c in sorted(cands, key=lambda c: -en[c]):      # 不足则补满
        if len(picked) >= k: break
        if c not in picked: picked.append(c)
    return picked[:k]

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
    cells = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
    sz = {c: BM.block_bytes(blk[c], tau=0.10, header_bytes=HDR, bits=8) for c in cells}
    small = [c for c in cells if sz[c] <= CAP]

    top1 = max(small, key=lambda c: en[c])
    near = sorted(small, key=lambda c: max(abs(c[1]-top1[1]), abs(c[2]-top1[2])))[:N]
    arms = {
        "A_topN": sorted(cells, key=lambda c: -en[c])[:N],
        "B_nms": nms_pick(cells, en, N, dmin=2),
        "C_cluster": near,
    }
    for name, sel in arms.items():
        keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
        ks = set(sel)
        for c in cells:
            if c not in ks: keep[c] = 0.0
        kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(b["ego"]); BM.clear_blocks()
        pc = ds.post_process(b, {"ego": out})
        xs = max(c[2] for c in sel) - min(c[2] for c in sel)
        raws.append(dict(frame=idx, arm=name, box=np_of(pc[0]), score=np_of(pc[1]),
                         gt=np_of(pc[4]), xspan=xs, used=sum(sz[c] for c in sel)))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws), open("/home/ubuntu/causal.pkl", "wb"))
for a in ("A_topN", "B_nms", "C_cluster"):
    rs = [r for r in raws if r["arm"] == a]
    print(f"{a}: x跨度 {np.mean([r['xspan'] for r in rs]):.1f}  用字节 {np.mean([r['used'] for r in rs]):.0f}", flush=True)
print("完成", flush=True)

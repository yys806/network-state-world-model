# -*- coding: utf-8 -*-
"""1.2.8 配对诊断：A1 全池前9 / B1 小池前9 / C 保A1的ID改码率（Gemini 三臂拆解）"""
import sys, pickle, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8; CAP = 3125; K = 9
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

def run(keep_sel, tau_map, cells, nbh, nbw, L, b):
    keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
    ks = set(keep_sel)
    for c in cells:
        if c not in ks: keep[c] = 0.0
    kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
    BM.clear_blocks(); BM.clear_quant()
    if tau_map is not None: BM.set_quant_map(tau_map, bits=8, cells=CELLS, skip_ego=True)
    with torch.no_grad():
        BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = m(b["ego"]); BM.clear_blocks(); BM.clear_quant()
    return out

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

    A1 = sorted(cells, key=lambda c: -en[c])[:K]
    B1 = sorted(small, key=lambda c: -en[c])[:K]
    B1_bytes = sum(sz[c] for c in B1)

    # C：保 A1 的 9 个 ID，二分搜全局 τ 使总字节 ≤ B1_bytes
    lo_t, hi_t, best = 0.10, 0.98, None
    for _ in range(12):
        mid = (lo_t + hi_t) / 2
        tot = sum(BM.block_bytes(blk[c], tau=mid, header_bytes=HDR, bits=8) for c in A1)
        if tot <= B1_bytes: best = (mid, tot); hi_t = mid
        else: lo_t = mid
    tau_c, c_bytes = best if best else (0.10, sum(sz[c] for c in A1))
    tau_map = np.zeros((L, nbh, nbw), np.float32)
    for (l,i,j) in A1: tau_map[l,i,j] = tau_c

    for name, sel, tm in (("A1", A1, None), ("B1", B1, None), ("C", A1, tau_map)):
        out = run(sel, tm, cells, nbh, nbw, L, b)
        pc = ds.post_process(b, {"ego": out})
        used = sum(sz[c] for c in sel) if name != "C" else c_bytes
        raws.append(dict(frame=idx, arm=name, box=np_of(pc[0]), score=np_of(pc[1]), gt=np_of(pc[4]),
                         used=used, tau=tau_c if name == "C" else 0.10, k=len(sel)))
    if (idx - lo) % 10 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} A1={sum(sz[c] for c in A1)}B B1={B1_bytes}B C(tau={tau_c:.2f})={c_bytes}B {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

pickle.dump(dict(raws=raws), open("/home/ubuntu/pairdiag.pkl", "wb"))
for a in ("A1","B1","C"):
    rs=[r for r in raws if r["arm"]==a]
    print(f"{a}: 平均字节 {np.mean([r['used'] for r in rs]):.0f}  平均块数 {np.mean([r['k'] for r in rs]):.1f}  τ {np.mean([r['tau'] for r in rs]):.2f}", flush=True)
print("完成", flush=True)

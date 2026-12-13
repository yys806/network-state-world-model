# -*- coding: utf-8 -*-
"""债2 终局：同一份预测框，本地 40 点 AP vs 官方 OpenCOOD 评测函数"""
import sys, collections
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils import eval_utils_airv2x as EV
import v2xvit_blockmask_v4 as BM
from shapely.geometry import MultiPoint

LO, HI = 300, 399
cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
dev = torch.device("cuda")
m = train_utils.create_model(cfg).to(dev).eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); BM.install()

stat = {0.5: {"fp": [], "tp": [], "score": [], "gt": []}}
mine = []

def poly(c):
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]
    q = MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area > 0 else None

def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0

for idx in range(LO, HI + 1):
    b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
    with torch.no_grad():
        BM.clear_blocks(); BM.clear_quant()
        out = m(b["ego"])
    pc = ds.post_process(b, {"ego": out})
    np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    bx = np_of(pc[0]); sc = np_of(pc[1]); gt = np_of(pc[4])
    bx = np.asarray(bx, dtype=float).reshape(-1, 8, 3)
    gt = np.asarray(gt, dtype=float).reshape(-1, 8, 3)
    sc = np.asarray(sc, dtype=float).reshape(-1)
    EV.caluclate_tp_fp(torch.from_numpy(bx), torch.from_numpy(sc), torch.from_numpy(gt), stat, 0.5)
    mine.append((bx, sc, gt))
    if idx % 25 == 0:
        print(f"  {idx-LO+1}/{HI-LO+1}", flush=True)

ap_official = EV.calculate_ap(stat, 0.5, True)
print("官方评测返回：", ap_official if not isinstance(ap_official, tuple) else ap_official, flush=True)

# 本地 40 点
dets, ngt = [], 0
for sid, (bx, sc, gt) in enumerate(mine):
    gts = [g for g in (poly(c) for c in gt) if g is not None]
    ngt += len(gts)
    for k in range(len(bx)):
        dets.append((float(sc[k]), sid, poly(bx[k]), gts))
dets.sort(key=lambda t: -t[0])
matched = collections.defaultdict(set); tp = fp = 0; rec, prec = [], []
for s, sid, dp, gts in dets:
    best, bj = -1.0, -1
    for j, g in enumerate(gts):
        if j in matched[sid]: continue
        v = iou(dp, g)
        if v > best: best, bj = v, j
    if best >= 0.5 and bj >= 0: matched[sid].add(bj); tp += 1
    else: fp += 1
    rec.append(tp/ngt); prec.append(tp/max(tp+fp,1))
rec = np.array(rec); prec = np.array(prec)
mp = prec.copy()
for i in range(len(mp)-2,-1,-1): mp[i] = max(mp[i], mp[i+1])
q = np.linspace(0,1,41)[1:]
ap40 = float(np.mean([mp[np.where(rec>=t)[0][0]] if (rec>=t).any() else 0.0 for t in q]))
print(f"本地 40 点 AP = {ap40*100:.2f}", flush=True)

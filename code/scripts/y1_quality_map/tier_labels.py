# -*- coding: utf-8 -*-
"""1.1.8：能量分档 × 删除规模 k 的嵌套组删除，生成档级标签"""
import argparse, json, random, sys, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM
from shapely.geometry import MultiPoint

CELLS = 24; Hf, Wf = 100, 352


def poly(c):
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(c).reshape(-1, 3)]
    q = MultiPoint(pts).convex_hull
    return q if q.is_valid and q.area > 0 else None


def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def soft_f1(pc):
    """连续软 F1：softP = Σ(IoU×score)/Σscore，softR = Σ(IoU_best)/N_gt"""
    np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    bx = np.asarray(np_of(pc[0]), float).reshape(-1, 8, 3)
    sc = np.asarray(np_of(pc[1]), float).reshape(-1)
    gt = np.asarray(np_of(pc[4]), float).reshape(-1, 8, 3)
    gp = [g for g in (poly(c) for c in gt) if g is not None]
    if not gp or len(bx) == 0:
        return 0.0
    ious = np.zeros((len(bx), len(gp)))
    for k in range(len(bx)):
        p = poly(bx[k])
        if p is None: continue
        for j, g in enumerate(gp):
            ious[k, j] = iou(p, g)
    best_per_det = ious.max(axis=1) if ious.size else np.zeros(len(bx))
    best_per_gt = ious.max(axis=0) if ious.size else np.zeros(len(gp))
    s = sc.sum()
    if s <= 0:
        return 0.0
    soft_p = float((best_per_det * sc).sum() / s)
    soft_r = float(best_per_gt.sum() / len(gp))
    if soft_p + soft_r <= 0:
        return 0.0
    return 2 * soft_p * soft_r / (soft_p + soft_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="100:139")
    ap.add_argument("--ks", default="9,25,50")
    ap.add_argument("--out", default="/home/ubuntu/tier_labels.json")
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.frames.split(":")]
    ks = [int(x) for x in args.ks.split(",")]

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    m = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False); BM.install()

    def run_mask(keep, batch):
        kg = torch.from_numpy(keep.astype(np.float32)).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(batch["ego"]); BM.clear_blocks()
        return soft_f1(ds.post_process(batch, {"ego": out}))

    rows = []
    prng = random.Random(20261203)
    t0 = time.time()
    for idx in range(lo, hi + 1):
        b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
        with torch.no_grad():
            BM.clear_blocks(); BM.clear_quant()
            out = m(b["ego"])
            feat = BM.last_feat()
        L = feat.shape[1]
        core = feat[0, :, :, :, :-3]                     # (L,H,W,C)
        ph = (CELLS - core.shape[1] % CELLS) % CELLS
        pw = (CELLS - core.shape[2] % CELLS) % CELLS
        x = torch.nn.functional.pad(core, (0, 0, 0, pw, 0, ph))
        nbh, nbw = (core.shape[1] + ph) // CELLS, (core.shape[2] + pw) // CELLS
        blk = x.view(L, nbh, CELLS, nbw, CELLS, -1).permute(0, 1, 3, 2, 4, 5)   # (L,nbh,nbw,c,c,C)
        en = blk.float().pow(2).sum(dim=(3, 4, 5)).sqrt().cpu().numpy()          # (L,nbh,nbw)
        full = np.ones((L, nbh, nbw), np.float32); full[0] = 1.0
        q0 = soft_f1(ds.post_process(b, {"ego": out}))
        cells = [(l, i, j) for l in range(1, L) for i in range(nbh) for j in range(nbw)]
        vals = np.array([en[l, i, j] for l, i, j in cells])
        qs = np.percentile(vals, [33.3, 66.7])
        tiers = {"low": [c for c, v in zip(cells, vals) if v <= qs[0]],
                 "mid": [c for c, v in zip(cells, vals) if qs[0] < v <= qs[1]],
                 "high": [c for c, v in zip(cells, vals) if v > qs[1]]}
        for tname, pool in tiers.items():
            for k in ks:
                if len(pool) < k: continue
                drop = prng.sample(pool, k)
                keep = full.copy()
                for (l, i, j) in drop:
                    keep[l, i, j] = 0.0
                q = run_mask(keep, b)
                rows.append(dict(frame=idx, tier=tname, k=k, q0=q0, q=q, dq=q0 - q))
        print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} Q0={q0:.4f} {(time.time()-t0)/(idx-lo+1):.0f}s/帧", flush=True)

    json.dump(dict(rows=rows), open(args.out, "w"))
    print("\n档位   k   样本  ΔQ均值   标准差   信噪比")
    for tname in ("low", "mid", "high"):
        for k in ks:
            d = np.array([r["dq"] for r in rows if r["tier"] == tname and r["k"] == k])
            d = d[~np.isnan(d)]
            if len(d) == 0: continue
            print(f"{tname:5s} {k:3d} {len(d):5d}  {d.mean():+.4f}  {d.std():.4f}  {abs(d.mean())/d.std() if d.std()>0 else float('inf'):6.2f}", flush=True)
    print("完成", args.out, flush=True)


if __name__ == "__main__":
    main()

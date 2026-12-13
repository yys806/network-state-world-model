# -*- coding: utf-8 -*-
"""1.1.9 等字节换块：20 kB 工作点上，换掉能量集合尾部 20% 字节，看质量掉多少"""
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
    np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
    bx = np.asarray(np_of(pc[0]), float).reshape(-1, 8, 3)
    sc = np.asarray(np_of(pc[1]), float).reshape(-1)
    gt = np.asarray(np_of(pc[4]), float).reshape(-1, 8, 3)
    gp = [g for g in (poly(c) for c in gt) if g is not None]
    if not gp or len(bx) == 0: return 0.0
    ious = np.zeros((len(bx), len(gp)))
    for k in range(len(bx)):
        p = poly(bx[k])
        if p is None: continue
        for j, g in enumerate(gp):
            ious[k, j] = iou(p, g)
    bd = ious.max(axis=1); bg = ious.max(axis=0)
    s = sc.sum()
    if s <= 0: return 0.0
    sp = float((bd * sc).sum() / s); sr = float(bg.sum() / len(gp))
    return 0.0 if sp + sr <= 0 else 2*sp*sr/(sp+sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="300:319")
    ap.add_argument("--n_swap", type=int, default=10)
    ap.add_argument("--budget", type=int, default=20480)
    ap.add_argument("--out", default="/home/ubuntu/swap_labels.json")
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.frames.split(":")]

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
            out = m(b["ego"]); feat = BM.last_feat()
        L = feat.shape[1]
        core = feat[0, :, :, :, :-3]
        ph = (CELLS - core.shape[1] % CELLS) % CELLS
        pw = (CELLS - core.shape[2] % CELLS) % CELLS
        x = torch.nn.functional.pad(core, (0, 0, 0, pw, 0, ph))
        nbh, nbw = (core.shape[1]+ph)//CELLS, (core.shape[2]+pw)//CELLS
        blk = x.view(L, nbh, CELLS, nbw, CELLS, -1).permute(0, 1, 3, 2, 4, 5)
        en = blk.float().pow(2).sum(dim=(3,4,5)).sqrt().cpu().numpy()
        cells = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
        sizes = {}
        for (l,i,j) in cells:
            sizes[(l,i,j)] = BM.block_bytes(blk[l,i,j], tau=0.10, header_bytes=8, bits=8)
        ranked = sorted(cells, key=lambda c: -en[c])
        # 能量装到预算
        S, used = [], 0
        for c in ranked:
            if used + sizes[c] <= args.budget:
                S.append(c); used += sizes[c]
        if not S: continue
        full = np.ones((L, nbh, nbw), np.float32); full[0] = 1.0
        q0 = soft_f1(ds.post_process(b, {"ego": out}))
        # 尾部 20% 字节
        tail, acc = [], 0
        for c in sorted(S, key=lambda c: sizes[c]):
            if acc >= 0.2 * used: break
            tail.append(c); acc += sizes[c]
        tail_set = set(tail); tail_bytes = sum(sizes[c] for c in tail)
        pool = [c for c in cells if c not in tail_set and c not in S]
        for _ in range(args.n_swap):
            if not pool: break
            cand = pool[:]; prng.shuffle(cand)
            add, acc2 = [], 0
            for c in cand:
                if acc2 + sizes[c] <= tail_bytes * 1.1:
                    add.append(c); acc2 += sizes[c]
            if abs(acc2 - tail_bytes) > 0.1 * tail_bytes or not add: continue
            keep = full.copy()
            for c in tail: keep[c] = 0.0
            for c in add: keep[c] = 1.0
            q = run_mask(keep, b)
            rows.append(dict(frame=idx, q0=q0, q=q, dq=q - q0,
                             tail_bytes=tail_bytes, add_bytes=acc2, n_tail=len(tail), n_add=len(add)))
        print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} Q0={q0:.4f} 换{len(tail)}→{len(add)}块 {(time.time()-t0)/(idx-lo+1):.0f}s/帧", flush=True)

    json.dump(dict(rows=rows), open(args.out, "w"))
    d = np.array([r["dq"] for r in rows])
    print(f"\n换块样本 {len(d)}  ΔQ均值={d.mean():+.4f}  标准差={d.std():.4f}  信噪比={abs(d.mean())/d.std() if d.std()>0 else float('inf'):.2f}")
    print(f"ΔQ<0（换块变差）占比 {(d<0).mean():.1%}   ΔQ>0（换块变好）占比 {(d>0).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()

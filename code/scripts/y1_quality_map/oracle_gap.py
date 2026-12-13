# -*- coding: utf-8 -*-
"""1.1.10 Oracle 差距：贪心换块逼近局部最优，量 gap = Q_best - Q_energy"""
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
    bd = ious.max(axis=1); bg = ious.max(axis=0); s = sc.sum()
    if s <= 0: return 0.0
    sp = float((bd*sc).sum()/s); sr = float(bg.sum()/len(gp))
    return 0.0 if sp+sr <= 0 else 2*sp*sr/(sp+sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="300:318:2")
    ap.add_argument("--budgets", default="5120,10240,20480")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--out", default="/home/ubuntu/oracle_gap.json")
    args = ap.parse_args()
    a, b_, step = [int(x) for x in args.frames.split(":")]
    frames = list(range(a, b_ + 1, step))
    budgets = [int(x) for x in args.budgets.split(",")]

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
    for fi, idx in enumerate(frames):
        bt = ds.collate_batch_test([ds[idx]]); bt["ego"] = train_utils.to_device(bt["ego"], dev)
        with torch.no_grad():
            BM.clear_blocks(); BM.clear_quant()
            m(bt["ego"]); feat = BM.last_feat()
        L = feat.shape[1]
        core = feat[0, :, :, :, :-3]
        ph = (CELLS - core.shape[1] % CELLS) % CELLS
        pw = (CELLS - core.shape[2] % CELLS) % CELLS
        x = torch.nn.functional.pad(core, (0, 0, 0, pw, 0, ph))
        nbh, nbw = (core.shape[1]+ph)//CELLS, (core.shape[2]+pw)//CELLS
        blk = x.view(L, nbh, CELLS, nbw, CELLS, -1).permute(0, 1, 3, 2, 4, 5)
        en = blk.float().pow(2).sum(dim=(3,4,5)).sqrt().cpu().numpy()
        cells = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
        sz = {c: BM.block_bytes(blk[c], tau=0.10, header_bytes=8, bits=8) for c in cells}
        ranked = sorted(cells, key=lambda c: -en[c])
        for B in budgets:
            S, used = [], 0
            for c in ranked:
                if used + sz[c] <= B:
                    S.append(c); used += sz[c]
            if not S: continue
            full = np.ones((L, nbh, nbw), np.float32); full[0] = 1.0
            def q_of(sel):
                k = full.copy()
                for c in cells: k[c] = 1.0 if c in sel else 0.0
                return run_mask(k, bt)
            qE = q_of(set(S))
            cur, qcur = set(S), qE
            for r in range(args.rounds):
                out_pool = [c for c in cells if c not in cur]
                if not out_pool: break
                # 取当前集合里字节最小的块做待换
                victim = min(cur, key=lambda c: sz[c])
                vb = sz[victim]
                better = None; bestq = qcur
                for _ in range(args.cands):
                    cand = [c for c in out_pool if sz[c] <= vb * 1.1]
                    if not cand: break
                    pick = prng.sample(cand, min(len(cand), 3))
                    new = (cur - {victim}) | set(pick)
                    if sum(sz[c] for c in new) > B: continue
                    q = q_of(new)
                    if q > bestq + 1e-6:
                        bestq, better = q, new
                if better is None: break
                cur, qcur = better, bestq
            rows.append(dict(frame=idx, budget=B, q_energy=qE, q_best=qcur, gap=qcur-qE))
            print(f"  {idx} B={B//1024}kB Q_E={qE:.4f} Q_best={qcur:.4f} gap={qcur-qE:+.4f}", flush=True)
        print(f"帧 {fi+1}/{len(frames)} {(time.time()-t0)/(fi+1):.0f}s/帧", flush=True)

    json.dump(dict(rows=rows), open(args.out, "w"))
    print("\n预算  帧数   Q_E均值   Q_best均值   gap均值   gap>0帧数")
    for B in budgets:
        d = [r for r in rows if r["budget"] == B]
        if not d: continue
        g = np.array([r["gap"] for r in d])
        print(f"{B//1024:4d}kB {len(d):5d}  {np.mean([r['q_energy'] for r in d]):.4f}  {np.mean([r['q_best'] for r in d]):.4f}  {g.mean():+.4f}  {(g>1e-6).sum()}/{len(d)}", flush=True)


if __name__ == "__main__":
    main()

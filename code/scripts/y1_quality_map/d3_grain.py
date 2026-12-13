# -*- coding: utf-8 -*-
"""1.1.7 D3：差分粒度定标（单块 vs 3x3 超块）"""
import argparse, json, random, sys, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM
from shapely.geometry import MultiPoint

CELLS = 24
Hf, Wf = 100, 352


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
    if not gp:
        return float("nan"), 0, 0, 0
    order = np.argsort(-sc)
    used = set(); tp = 0
    for k in order:
        p = poly(bx[k])
        if p is None: continue
        best, bj = -1.0, -1
        for j, g in enumerate(gp):
            if j in used: continue
            v = iou(p, g)
            if v > best: best, bj = v, j
        if best >= 0.5 and bj >= 0: used.add(bj); tp += 1
    fp = len(bx) - tp; fn = len(gp) - tp
    f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
    return f1, tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="300:329")
    ap.add_argument("--n_single", type=int, default=5)
    ap.add_argument("--n_super", type=int, default=3)
    ap.add_argument("--out", default="/home/ubuntu/d3_grain.json")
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

    L, nbh, nbw = 7, 5, 15

    def run_with_mask(keep_blk, batch):
        kg = torch.from_numpy(keep_blk.astype(np.float32)).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        with torch.no_grad():
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
            out = m(batch["ego"])
            BM.clear_blocks()
        return soft_f1(ds.post_process(batch, {"ego": out}))

    rows = []
    prng = random.Random(20261203)
    t0 = time.time()
    for idx in range(lo, hi + 1):
        b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
        full = np.ones((L, nbh, nbw), np.float32); full[0] = 1.0     # 自车永远保留
        f1_0, tp0, fp0, fn0 = run_with_mask(full, b)
        # 单块
        for _ in range(args.n_single):
            l = prng.randrange(1, L); i = prng.randrange(nbh); j = prng.randrange(nbw)
            k = full.copy(); k[l, i, j] = 0.0
            f1, *_ = run_with_mask(k, b)
            rows.append(dict(frame=idx, kind="single", pos=[l, i, j], q0=f1_0, q=f1))
        # 超块 3x3
        for _ in range(args.n_super):
            l = prng.randrange(1, L)
            i = prng.randrange(0, nbh - 2); j = prng.randrange(0, nbw - 2)
            k = full.copy(); k[l, i:i + 3, j:j + 3] = 0.0
            f1, *_ = run_with_mask(k, b)
            rows.append(dict(frame=idx, kind="super", pos=[l, i, j], q0=f1_0, q=f1))
        print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} Q0={f1_0:.4f} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

    json.dump(dict(rows=rows), open(args.out, "w"))
    for kind in ("single", "super"):
        d = np.array([r["q0"] - r["q"] for r in rows if r["kind"] == kind])
        d = d[~np.isnan(d)]
        mu, sd = float(d.mean()), float(d.std())
        print(f"{kind}: n={len(d)} Δ均值={mu:+.4f} 标准差={sd:.4f} 信噪比={abs(mu)/sd if sd>0 else float('inf'):.2f}", flush=True)
    print("完成", args.out, flush=True)


if __name__ == "__main__":
    main()

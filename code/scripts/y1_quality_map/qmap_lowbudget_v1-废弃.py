#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 3.0.3 低预算选块上界（本地定稿版，未上云）

设计见 record/3.0.3--低预算选块上界-规格.md：
  每帧 4 臂 = G（能量贪心 1 次）+ R30（换 30% 12 次）+ R60（换 60% 12 次）+ A（全随机 6 次）
  观测量 = 连续软 F1（score>=0.05，置信度×IoU 加权）+ 落盘原始框供离线算 AP@0.5
  只用验证块 800-1039，测试块不读。

用法：
  python qmap_lowbudget.py --start 800 --frames 240 --budget 61440 --out /home/ubuntu/qb60.json
"""
import argparse, json, pickle, random, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

TAU_HEAD, TAU_TAIL = 0.05, 0.20
SCORE_MIN = 0.05
N_R30, N_R60, N_A = 12, 12, 6
CKPT = "/home/ubuntu/ckpt/v2xvit/best.pth"


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.idxs[i], self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def slice_ranked(feat, cells, nb_h, nb_w):
    L, H, W, C = feat.shape
    out = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel():
                    out.append((float(blk.abs().mean()), l, bh, bw, blk))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=800)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--budget", type=int, default=61440)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--khead", type=int, default=6, help="低预算下头部低 τ 的块数，按预算等比缩")
    ap.add_argument("--out", default="/home/ubuntu/qb.json")
    args = ap.parse_args()

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(CKPT, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    idxs = list(range(args.start, min(len(ds), args.start + args.frames * args.every), args.every))
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False, num_workers=4,
                        collate_fn=lambda x: x[0])
    print(f"[init] 帧 {len(idxs)}（{idxs[0]}–{idxs[-1]}） 预算 {args.budget//1024} kB "
          f"臂 G1/R30×{N_R30}/R60×{N_R60}/A×{N_A}", flush=True)

    rows, raws, t0 = [], [], time.time()
    shape = {}

    def run_plan(sel):
        L = shape["L"]
        tm = np.zeros((L, shape["nh"], shape["nw"]), dtype=np.float32); tm[0, :, :] = 1.0
        km = np.zeros((L, shape["nh"], shape["nw"]), dtype=bool); km[0, :, :] = True
        for r, tau, b in sel:
            tm[r[1], r[2], r[3]] = tau; km[r[1], r[2], r[3]] = True
        BM.clear_blocks(); BM.clear_quant()
        BM.set_quant_map(tm, bits=8, cells=args.cells)
        kg = torch.from_numpy(km).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
        Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
        BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks(); BM.clear_quant()
        res = ds.post_process(batch, {"ego": out})
        box, score = res[0], res[1]
        gtf = res[4] if len(res) >= 5 else res[3]
        _b = np.atleast_2d(box.detach().cpu().numpy() if hasattr(box, "detach") else np.asarray(box))
        _s = np.asarray(score.reshape(-1) if hasattr(score, "reshape") else score).reshape(-1)
        _g = np.atleast_2d(gtf.detach().cpu().numpy() if hasattr(gtf, "detach") else np.asarray(gtf))
        from shapely.geometry import Polygon
        def _poly(c):
            q = Polygon([(float(p[0]), float(p[1])) for p in c[:4]])
            return q if q.is_valid else q.buffer(0)
        gp = [_poly(c) for c in _g]
        dets = [(i, float(_s[i]), _poly(_b[i])) for i in range(len(_s)) if _s[i] >= SCORE_MIN]
        dets.sort(key=lambda t: -t[1])
        used_g, num, den = set(), 0.0, 0.0
        for i, sc, dp in dets:
            den += sc
            best, bj = 0.0, -1
            for j, g in enumerate(gp):
                if j in used_g:
                    continue
                try:
                    u = dp.union(g).area
                    v = dp.intersection(g).area / u if u > 0 else 0.0
                except Exception:
                    v = 0.0
                if v > best:
                    best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used_g.add(bj); num += sc * best
        soft = 2.0 * num / max(len(gp) + den, 1e-9)
        return float(soft), _b, _s, len(gp), len(used_g), len(dets) - len(used_g)

    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks(); BM.clear_quant()
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nh = (H + args.cells - 1) // args.cells
            nw = (W + args.cells - 1) // args.cells
            shape.update(L=L, nh=nh, nw=nw)
            ranked = slice_ranked(x, args.cells, nh, nw)
            cache = {(r[1], r[2], r[3]): {t: BM.block_bytes(r[4], tau=t) for t in (TAU_HEAD, TAU_TAIL)}
                     for r in ranked}
            key = lambda r: (r[1], r[2], r[3])
            if step == 0:
                assert len(ranked) > 100, f"块数异常 {len(ranked)}"

            # 贪心基准
            used, base = 0, []
            for i, r in enumerate(ranked):
                tau = TAU_HEAD if i < args.khead else TAU_TAIL
                b = cache[key(r)][tau]
                if used + b > args.budget:
                    break
                used += b; base.append((r, tau, b))
            K = len(base)
            if step == 0:
                assert 5 <= K <= 40, f"K 异常 {K}（预算 {args.budget}）"
                print(f"[chk] K={K} used={used}", flush=True)

            prng = random.Random(20261202 + int(idx) * 7 + args.budget // 1024)

            def arm_replace(frac, n):
                reps = []
                n_rep = max(1, int(round(frac * K)))
                for _ in range(n):
                    drop = set(prng.sample(range(K), min(n_rep, K)))
                    sel = [base[i] for i in range(K) if i not in drop]
                    u = sum(b for _, _, b in sel)
                    pool = ranked[K:min(len(ranked), 3 * K)]
                    cand = pool[:]
                    prng.shuffle(cand)
                    got = 0
                    for r in cand:
                        if got >= len(drop):
                            break
                        b = cache[key(r)][TAU_TAIL]
                        if u + b > args.budget:
                            continue
                        u += b; sel.append((r, TAU_TAIL, b)); got += 1
                    reps.append((sel, u))
                return reps

            def arm_random(n):
                reps = []
                for _ in range(n):
                    cand = ranked[:]
                    prng.shuffle(cand)
                    sel, u = [], 0
                    for r in cand:
                        b = cache[key(r)][TAU_TAIL]
                        if u + b > args.budget:
                            continue
                        u += b; sel.append((r, TAU_TAIL, b))
                        if len(sel) >= K:
                            break
                    reps.append((sel, u))
                return reps

            plans = [("G", base, used, 1.0)]
            for i, (sel, u) in enumerate(arm_replace(0.3, N_R30)):
                plans.append(("R30", sel, u, 0.7))
            for i, (sel, u) in enumerate(arm_replace(0.6, N_R60)):
                plans.append(("R60", sel, u, 0.4))
            for i, (sel, u) in enumerate(arm_random(N_A)):
                plans.append(("A", sel, u, 0.0))

            for arm, sel, u, ov in plans:
                assert sel, f"{arm} 空集"
                soft, bx, sc, ngt, ntp, nfp = run_plan(sel)
                base_keys = {(r[1], r[2], r[3]) for r in base}
                sel_keys = {(r[1], r[2], r[3]) for r in sel}
                ov_actual = len(base_keys & sel_keys) / max(len(base_keys), 1)
                rows.append(dict(frame=int(idx), arm=arm, soft=soft, used=int(u), k=len(sel),
                                 gt=ngt, tp=ntp, fp=nfp, overlap=ov_actual))
                raws.append(dict(frame=int(idx), arm=arm, box=bx, score=sc))

            with open(args.out, "w", encoding="utf-8") as fh:      # 每帧落盘
                json.dump(dict(start=args.start, frames=len(idxs), budget=args.budget, rows=rows), fh,
                          ensure_ascii=False)
            if (step + 1) % 5 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.1f}s/帧 剩余 {(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    pkl = args.out[:-5] + ".pkl" if args.out.endswith(".json") else args.out + ".pkl"
    with open(pkl, "wb") as fh:
        pickle.dump(raws, fh)
    print(f"\n完成 {len(rows)} 条 → {args.out}；原始框 {len(raws)} 组 → {pkl} 用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()

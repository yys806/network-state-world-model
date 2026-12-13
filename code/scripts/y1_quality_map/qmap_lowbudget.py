#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 3.0.3 低预算选块上界（v2，按 Gemini 审阅整改；未上云）

整改对应 Gemini 2026-12-02 审阅五条：
  1. 全部块统一单 τ 编码（0.20）→ 各臂只差「选哪些块」，不差量化强度；
  2. 所有臂一律 continue 装满同一字节上限（不 break）→ 消除字节利用率混杂；
  3. 每块记录 (l,bh,bw)+能量+字节 → 关二与逐块归因可算；
  4. 落盘原始框 + GT → 离线可算 AP@0.5；
  5. 增设 EGO（只留自车层）与 FULL（τ=0 全传）两个锚点，给软 F1 提供尺度。

每帧前向：EGO 1 + G 1 + R30×12 + R60×12 + A×6 + FULL 1 = 33

用法：
  python qmap_lowbudget.py --start 800 --frames 240 --budget 61440 --out /home/ubuntu/qb60.json
"""
import argparse, json, pickle, random, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from shapely.geometry import Polygon

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM

TAU = 0.20          # 默认；可用 --tau 覆盖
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


def np_of(t):
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return np.asarray(t)


def slice_ranked(feat, cells, nh, nw):
    L, H, W, _ = feat.shape
    out = []
    for l in range(1, L):
        for bh in range(nh):
            for bw in range(nw):
                b = feat[l, bh * cells:min(H, (bh + 1) * cells),
                         bw * cells:min(W, (bw + 1) * cells), :]
                if b.numel():
                    out.append((float(b.abs().mean()), l, bh, bw, b))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    global TAU
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=800)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--budget", type=int, default=61440)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--tau", type=float, default=0.20, help="统一编码强度")
    ap.add_argument("--out", default="/home/ubuntu/qb.json")
    args = ap.parse_args()
    TAU = float(args.tau)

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
    print(f"[init] 帧 {len(idxs)}（{idxs[0]}–{idxs[-1]}） 预算 {args.budget//1024} kB τ={TAU} "
          f"臂 EGO/G/R30×{N_R30}/R60×{N_R60}/A×{N_A}/FULL", flush=True)

    rows, raws, t0 = [], [], time.time()
    shape = {}

    def soft_f1(box, score, gtf):
        if box is None or score is None:
            g = np.atleast_2d(np_of(gtf)) if gtf is not None else np.zeros((0, 8, 3))
            return 0.0, int(g.shape[0]), 0, 0
        b, s, g = np.atleast_2d(np_of(box)), np_of(score).reshape(-1), np.atleast_2d(np_of(gtf))
        if len(s) == 0 or b.size == 0:
            return 0.0, int(g.shape[0]), 0, 0

        def poly(c):
            q = Polygon([(float(p[0]), float(p[1])) for p in c[:4]])
            return q if q.is_valid else q.buffer(0)

        gp = [poly(c) for c in g]
        dets = []
        for i in range(len(s)):
            if s[i] >= SCORE_MIN:
                dets.append((float(s[i]), poly(b[i])))
        dets.sort(key=lambda t: -t[0])
        used, num, den = set(), 0.0, 0.0
        for sc, pp in dets:
            den += sc
            best, bj = 0.0, -1
            for j, q in enumerate(gp):
                if j in used:
                    continue
                try:
                    u = pp.union(q).area
                    v = pp.intersection(q).area / u if u > 0 else 0.0
                except Exception:
                    v = 0.0
                if v > best:
                    best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used.add(bj); num += sc * best
        return 2.0 * num / max(len(gp) + den, 1e-9), len(gp), len(used), max(0, len(dets) - len(used))

    def run_plan(sel):
        L, nh, nw = shape["L"], shape["nh"], shape["nw"]
        tm = np.zeros((L, nh, nw), dtype=np.float32); tm[0, :, :] = 1.0
        km = np.zeros((L, nh, nw), dtype=bool); km[0, :, :] = True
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
        gtf = res[4] if len(res) >= 5 else res[3]
        sf, ngt, ntp, nfp = soft_f1(res[0], res[1], gtf if gtf is not None else np.zeros((0, 8, 3)))
        return sf, ngt, ntp, nfp, np_of(res[0]), np_of(res[1]), np_of(gtf)

    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks(); BM.clear_quant()
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, _ = x.shape
            nh, nw = (H + args.cells - 1) // args.cells, (W + args.cells - 1) // args.cells
            shape.update(L=L, nh=nh, nw=nw)
            ranked_all = slice_ranked(x, args.cells, nh, nw)
            # 剔除补零层/空块：能量≈0 的块只占 8 B 头，若保留会把 K 撑大并稀释指标
            ranked = [r for r in ranked_all if r[0] > 1e-6]
            if step == 0:
                print(f"[chk] 块总数 {len(ranked_all)} → 有效 {len(ranked)}（剔除补零 {len(ranked_all)-len(ranked)}）", flush=True)
            key = lambda r: (r[1], r[2], r[3])
            cache = {key(r): BM.block_bytes(r[4], tau=TAU) for r in ranked}
            cache0 = {key(r): BM.block_bytes(r[4], tau=0.0) for r in ranked}

            def fill(order):
                sel, used = [], 0
                for r in order:
                    b = cache[key(r)]
                    if used + b > args.budget:
                        continue
                    used += b; sel.append((r, TAU, b))
                return sel, used

            G, uG = fill(ranked)
            K = len(G)
            if step == 0:
                assert 4 <= K <= 80, f"K 异常 {K}（预算 {args.budget}）"
                print(f"[chk] K={K} used={uG} 块均 {uG/max(K,1)/1024:.1f} kB", flush=True)

            prng = random.Random(20261202 + int(idx) * 7 + args.budget // 1024)
            gkeys0 = {key(s[0]) for s in G}
            mid = [r for r in ranked[:min(len(ranked), 3 * K)] if key(r) not in gkeys0]

            def mk_replace(frac, n):
                out, nrep = [], max(1, int(round(frac * K)))
                for _ in range(n):
                    drop = set(prng.sample(range(K), nrep))
                    sel = [G[i] for i in range(K) if i not in drop]
                    used = sum(b for _, _, b in sel)
                    cand = mid[:]
                    prng.shuffle(cand)
                    got = 0
                    have = {key(s[0]) for s in sel}
                    for r in cand:
                        if got >= nrep:
                            break
                        if key(r) in have:
                            continue
                        b = cache[key(r)]
                        if used + b > args.budget:
                            continue
                        used += b; sel.append((r, TAU, b)); have.add(key(r)); got += 1
                    if used < 0.95 * args.budget:
                        rest = [r for r in ranked if key(r) not in have]
                        prng.shuffle(rest)
                        for r in rest:
                            b = cache[key(r)]
                            if used + b > args.budget:
                                continue
                            used += b; sel.append((r, TAU, b))
                            if used >= 0.98 * args.budget:
                                break
                    out.append((sel, used))
                return out

            def mk_random(n):
                out = []
                for _ in range(n):
                    order = ranked[:]
                    prng.shuffle(order)
                    out.append(fill(order))
                return out

            plans = [("EGO", [], 0), ("G", G, uG)]
            plans += [("R30", s, u) for s, u in mk_replace(0.30, N_R30)]
            plans += [("R60", s, u) for s, u in mk_replace(0.60, N_R60)]
            plans += [("A", s, u) for s, u in mk_random(N_A)]

            gkeys = {key(r) for r, _, _ in G}
            for arm, sel, u in plans:
                assert sel or arm == "EGO", f"{arm} 空集"
                sf, ngt, ntp, nfp, bx, sc, gt = run_plan(sel)
                sk = {key(s[0]) for s in sel}
                rows.append(dict(frame=int(idx), arm=arm, soft=sf, used=int(u), k=len(sel),
                                 gt=ngt, tp=ntp, fp=nfp,
                                 overlap=round(len(gkeys & sk) / max(len(gkeys), 1), 4),
                                 blocks=[[s[0][1], s[0][2], s[0][3], round(s[0][0], 5), int(s[2])] for s in sel]))
                raws.append(dict(frame=int(idx), arm=arm, box=bx, score=sc, gt=gt))

            full_sel = [(r, 0.0, 0) for r in ranked]
            full_bytes = sum(cache0[key(r)] for r in ranked)
            sf, ngt, ntp, nfp, bx, sc, gt = run_plan(full_sel)
            rows.append(dict(frame=int(idx), arm="FULL", soft=sf, used=int(full_bytes), k=len(ranked),
                             gt=ngt, tp=ntp, fp=nfp, overlap=1.0, blocks=[]))
            raws.append(dict(frame=int(idx), arm="FULL", box=bx, score=sc, gt=gt))

            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(dict(start=args.start, frames=len(idxs), budget=args.budget, tau=TAU, rows=rows),
                          fh, ensure_ascii=False)
            if (step + 1) % 20 == 0:                 # 原始框中途落盘，防崩丢
                try:
                    with open(args.out[:-5] + "_raw.pkl", "wb") as fh:
                        pickle.dump(raws, fh)
                except Exception:
                    pass
            if (step + 1) % 5 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.1f}s/帧 剩余 {(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    pkl = args.out[:-5] + ".pkl" if args.out.endswith(".json") else args.out + ".pkl"
    with open(pkl, "wb") as fh:
        pickle.dump(raws, fh)
    print(f"\n完成 {len(rows)} 条 → {args.out}；原始框 {len(raws)} 组 → {pkl} 用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()

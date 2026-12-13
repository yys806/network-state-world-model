#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 3.0.5 学出来的逐帧选块器 vs 能量贪心（判决实验）

设计依据 Gemini 2026-12-02 审阅：
  1. 不用「位置权重」（那只是静态掩码），改用**块级动态特征打分器**：
     score(block) = w · [能量, 标准差, 层号, 距Top-1距离, 块字节, 行, 列]
  2. 采样用 **G 邻域扰动**：70% 换 1 块、20% 换 2 块（替补限能量 Top-40）、10% 全随机
  3. 划分：训练 800–884 / 隔离 885–894 / 验证 895–919（锁超参）/ 测试 920–1039（只跑一次）

流程：
  phase=train：跑训练+验证帧，落盘每个采样的软 F1 与所选块特征
  phase=test ：用训练好的 w 在测试帧上比较 G 与 L（学出来的选块器），落盘原始框

用法：
  python qmap_select_learn.py --phase train --out /home/ubuntu/sel_train.json
  python qmap_select_learn.py --phase test  --w /home/ubuntu/sel_w.json --out /home/ubuntu/sel_test.json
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

TAU = 0.10
SCORE_MIN = 0.05
CKPT = "/home/ubuntu/ckpt/v2xvit/best.pth"
N_SAMPLE = 24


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
                    out.append((float(b.abs().mean()), float(b.std()), l, bh, bw, b))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["train", "test"], required=True)
    ap.add_argument("--budget", type=int, default=20480)
    ap.add_argument("--start", type=int, default=0, help="起始帧")
    ap.add_argument("--tr", default="", help="训练帧段 如 100:289,300:344")
    ap.add_argument("--te", default="", help="测试帧段 如 400:499")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--w", default="")
    ap.add_argument("--out", default="/home/ubuntu/sel.json")
    args = ap.parse_args()

    def parse_ranges(s):
        out = []
        for part in s.split(","):
            a, b = part.split(":")
            out += list(range(int(a), int(b) + 1))
        return out

    if args.phase == "train":
        idxs = parse_ranges(args.tr) if args.tr else list(range(800, 885)) + list(range(895, 920))
    else:
        idxs = parse_ranges(args.te) if args.te else list(range(920, 1040))
    if args.start:
        idxs = [i for i in idxs if i >= args.start]
    print(f"[frames] {len(idxs)} 帧 {idxs[0]}-{idxs[-1]}", flush=True)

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
    assert not miss and not unexp
    BM.install()

    w = None
    if args.phase == "test":
        w = np.array(json.load(open(args.w))["w"], dtype=float)

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False, num_workers=4,
                        collate_fn=lambda x: x[0])
    print(f"[init] phase={args.phase} 帧 {len(idxs)}（{idxs[0]}–{idxs[-1]}） τ={TAU} 预算 {args.budget//1024} kB", flush=True)

    recs, raws, shape, t0 = [], [], {}, time.time()

    def soft_f1(box, score, gtf):
        if box is None or score is None:
            g = np.atleast_2d(np_of(gtf)) if gtf is not None else np.zeros((0, 8, 3))
            return 0.0, int(g.shape[0])
        b, s, g = np.atleast_2d(np_of(box)), np_of(score).reshape(-1), np.atleast_2d(np_of(gtf))
        if len(s) == 0:
            return 0.0, int(g.shape[0])

        def poly(c):
            q = Polygon([(float(p[0]), float(p[1])) for p in c[:4]])
            return q if q.is_valid else q.buffer(0)

        gp = [poly(c) for c in g]
        dets = sorted([(float(s[i]), poly(b[i])) for i in range(len(s)) if s[i] >= SCORE_MIN],
                      key=lambda t: -t[0])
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
        return 2.0 * num / max(len(gp) + den, 1e-9), len(gp)

    def run_plan(sel):
        L, nh, nw = shape["L"], shape["nh"], shape["nw"]
        tm = np.zeros((L, nh, nw), dtype=np.float32); tm[0, :, :] = 1.0
        km = np.zeros((L, nh, nw), dtype=bool); km[0, :, :] = True
        for r, tau, b in sel:
            tm[r[2], r[3], r[4]] = tau; km[r[2], r[3], r[4]] = True
        BM.clear_blocks(); BM.clear_quant()
        BM.set_quant_map(tm, bits=8, cells=args.cells)
        kg = torch.from_numpy(km).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
        Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
        BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks(); BM.clear_quant()
        res = ds.post_process(batch, {"ego": out})
        gtf = res[4] if len(res) >= 5 else res[3]
        sf, ngt = soft_f1(res[0], res[1], gtf)
        return sf, ngt, np_of(res[0]), np_of(res[1]), np_of(gtf)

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
            ranked = [r for r in ranked_all if r[0] > 1e-6]
            key = lambda r: (r[2], r[3], r[4])
            cache = {key(r): BM.block_bytes(r[5], tau=TAU) for r in ranked}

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
                assert 3 <= K <= 40, f"K 异常 {K}"

            # 特征：[能量, 标准差, 层, 行, 列, 字节, 距Top1]
            def fvec(r):
                top = ranked[0]
                d = float(np.hypot(r[3] - top[3], r[4] - top[4]))
                return [r[0], r[1], float(r[2]), float(r[3]), float(r[4]),
                        float(cache[key(r)]) / 1024.0, d]

            if args.phase == "train":
                sfG, ngt, _, _, _ = run_plan(G)
                recs.append(dict(frame=int(idx), kind="G", soft=sfG, k=K,
                                 feats=[fvec(s[0]) for s in G], used=int(uG)))

                def feasible_swap(nswap):
                    """删 nswap 块 → 塞 nswap 个新块 → 用剩余预算补齐；全程守 20 kB。
                    修 2026-12-02 的 bug：旧实现换块时把新块字节记 0、不检查预算，
                    实测 48.6% 训练样本超预算（最大 46.7 kB，预算 2.3 倍）。"""
                    if K <= nswap:
                        return None
                    drop = set(prng.sample(range(K), nswap))
                    ban = {key(G[i][0]) for i in drop}
                    kept = [G[i][0] for i in range(K) if i not in drop]
                    kept_keys = {key(r) for r in kept}
                    cand = [r for r in top40 if key(r) not in kept_keys
                            and key(r) not in ban and cache[key(r)] <= args.budget]
                    if len(cand) < nswap:
                        return None
                    prng.shuffle(cand)
                    seed = cand[:nswap] + kept
                    seed_keys = {key(r) for r in seed}
                    rest = [r for r in ranked if key(r) not in seed_keys and key(r) not in ban]
                    sel2, used2 = fill(seed + rest)
                    assert used2 <= args.budget, f"超预算 {used2}"
                    return sel2, used2

                prng = random.Random(20261202 + int(idx))
                top40 = ranked[:40]
                for j in range(N_SAMPLE):
                    u = prng.random()
                    got = None
                    if u < 0.7:
                        got = feasible_swap(1)
                    elif u < 0.9:
                        got = feasible_swap(2)
                    if got is None:
                        order = ranked[:]
                        prng.shuffle(order)
                        got = fill(order)
                    sel, used = got
                    assert used <= args.budget, f"超预算 {used} > {args.budget}"
                    assert len({key(s[0]) for s in sel}) == len(sel), "重复选块"
                    sel = [(s[0], s[1], cache[key(s[0])]) for s in sel]
                    sf, ngt2, _, _, _ = run_plan(sel)
                    recs.append(dict(frame=int(idx), kind="S", soft=sf, k=len(sel),
                                     feats=[fvec(s[0]) for s in sel], used=int(used)))
            else:
                # 测试：G 与 学出来的 L 各跑一次
                sfG, ngt, bx, sc, gt = run_plan(G)
                recs.append(dict(frame=int(idx), kind="G", soft=sfG, k=K, used=int(uG)))
                raws.append(dict(frame=int(idx), arm="G", box=bx, score=sc, gt=gt))
                # G_density：按「能量/字节」贪心，回答「L 是不是只赢在没除以字节」
                dens = sorted(ranked, key=lambda r: -(r[0] / max(cache[key(r)], 1)))
                Dsel, uD = fill(dens)
                sfD, _, bx, sc, gt = run_plan(Dsel)
                recs.append(dict(frame=int(idx), kind="D", soft=sfD, k=len(Dsel), used=int(uD)))
                raws.append(dict(frame=int(idx), arm="D", box=bx, score=sc, gt=gt))
                order = sorted(ranked, key=lambda r: -float(np.dot(w, fvec(r))))
                Lsel, uL = fill(order)
                sfL, ngt, bx, sc, gt = run_plan(Lsel)
                recs.append(dict(frame=int(idx), kind="L", soft=sfL, k=len(Lsel), used=int(uL)))
                raws.append(dict(frame=int(idx), arm="L", box=bx, score=sc, gt=gt))

            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(dict(phase=args.phase, tau=TAU, budget=args.budget, recs=recs), fh,
                          ensure_ascii=False)
            if (step + 1) % 5 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.1f}s/帧 剩余 {(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    if args.phase == "test":
        pkl = args.out[:-5] + ".pkl"
        with open(pkl, "wb") as fh:
            pickle.dump(raws, fh)
    print(f"\n完成 {len(recs)} 条 → {args.out} 用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()

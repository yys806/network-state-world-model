#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM D1 残差体检：边界池等预算随机组合 + 帧级 F1 残差

设计要点（两家会诊定稿 2026-12-01）：
  - 固定 Top-24 必选（能量序前 24 块），其余 12 块从「边界池」第 25–80 名里随机取
  - 每帧 S 次平衡采样（每个边界组出现次数尽量相等）
  - 只记帧级 F1（tp/fp/fn@0.5），不碰 AP（AP 是跨帧指标，不能逐帧拆）
  - 同时落盘每块的「入/出」与分组，供离线回归反解组级残差
  - 划分：默认只跑验证块 [800, 1040)，测试块 1070–1223 永不在本脚本中读取

输出：per-frame base_f1 / samples[{f1, groups, used, k}] / group_energy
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
from opencood.utils import eval_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24
TAU_HEAD, TAU_TAIL = 0.05, 0.20
K_TOP, POOL_HI = 12, 80
PICK_N = 20          # 从边界池抽多少块（Gemini 2026-12-02：放大效应量）
SCORE_MIN = 0.05     # 软 F1 的最低置信度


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
    ap.add_argument("--start", type=int, default=800, help="起始帧（验证块）")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--samples", type=int, default=20, help="每帧采样次数")
    ap.add_argument("--khead", type=int, default=20)
    ap.add_argument("--cells", type=int, default=CELLS)
    ap.add_argument("--budget", type=int, default=184320)
    ap.add_argument("--out", default="/home/ubuntu/qmap_resid.json")
    args = ap.parse_args()

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    idxs = list(range(args.start, min(len(ds), args.start + args.frames * args.every), args.every))
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False, num_workers=4,
                        collate_fn=lambda x: x[0])
    print(f"数据集 {len(ds)} 帧；本次 {len(idxs)} 帧（{idxs[0]}–{idxs[-1]}）；每帧 {args.samples} 次采样", flush=True)

    frames, t0 = [], time.time()

    def run_plan(sel):
        L = tm_shape[0]
        tm = np.zeros((L, nb_h, nb_w), dtype=np.float32); tm[0, :, :] = 1.0
        km = np.zeros((L, nb_h, nb_w), dtype=bool); km[0, :, :] = True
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
        from shapely.geometry import Polygon
        _b = box.detach().cpu().numpy() if hasattr(box, "detach") else np.asarray(box)
        _s = score.detach().cpu().numpy() if hasattr(score, "detach") else np.asarray(score)
        _g = gtf.detach().cpu().numpy() if hasattr(gtf, "detach") else np.asarray(gtf)
        _b = np.atleast_2d(_b); _s = np.asarray(_s).reshape(-1); _g = np.atleast_2d(_g)
        ngt = int(_g.shape[0])
        keep = _s >= SCORE_MIN
        def _poly(c):
            q = Polygon([(float(p[0]), float(p[1])) for p in c[:4]])
            return q if q.is_valid else q.buffer(0)
        gpolys = [_poly(c) for c in _g]
        dets = [(i, float(_s[i]), _poly(_b[i])) for i in range(len(_s)) if keep[i]]
        dets.sort(key=lambda t: -t[1])
        usedgt, num, den_det = set(), 0.0, 0.0
        for i, sc, dp in dets:
            den_det += sc
            best, bij = 0.0, -1
            for j, gp in enumerate(gpolys):
                if j in usedgt:
                    continue
                try:
                    u = dp.union(gp).area
                    v = dp.intersection(gp).area / u if u > 0 else 0.0
                except Exception:
                    v = 0.0
                if v > best:
                    best, bij = v, j
            if bij >= 0 and best >= 0.5:
                usedgt.add(bij); num += sc * best
        soft = 2.0 * num / max(ngt + den_det, 1e-9)
        return float(soft), len(usedgt), len(dets) - len(usedgt), ngt - len(usedgt), ngt

    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks(); BM.clear_quant()
            out0 = model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            tm_shape = (L,)
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells
            ranked = slice_ranked(x, args.cells, nb_h, nb_w)
            cache = {(r[1], r[2], r[3]): {t: BM.block_bytes(r[4], tau=t) for t in (0.0, TAU_HEAD, TAU_TAIL)}
                     for r in ranked}

            if step == 0:
                print(f"[dbg] cells={args.cells} khead={args.khead} TAU_HEAD={TAU_HEAD} TAU_TAIL={TAU_TAIL} budget={args.budget}", flush=True)
                print(f"[dbg] x={tuple(x.shape)} nb=({nb_h},{nb_w}) 块数={len(ranked)}", flush=True)
                for j, rr in enumerate(ranked[:5]):
                    c = cache[(rr[1], rr[2], rr[3])]
                    print(f"[dbg] ranked[{j}] l={rr[1]} bh={rr[2]} bw={rr[3]} blk={tuple(rr[4].shape)} "
                          f"E={rr[0]:.4f} bytes@0.05={c[TAU_HEAD]} @0.20={c[TAU_TAIL]} @0.0={c[0.0]}", flush=True)

            # 基线：冻结 S3（装不下就停）
            used, base = 0, []
            for i, r in enumerate(ranked):
                tau = TAU_HEAD if i < args.khead else TAU_TAIL
                b = cache[(r[1], r[2], r[3])][tau]
                if used + b > args.budget:
                    break
                used += b; base.append((r, tau, b))
            if step == 0:
                assert len(base) >= 10, f"基线块数异常 {len(base)}（<10，疑似权重未加载或块口径错）"
            if not (25 <= len(base) <= 45):
                print(f"[warn] 帧 {idx} 基线块数 {len(base)} 超出常规区间，已记录不中断", flush=True)
            base_f1, btp, bfp, bfn, bgt = run_plan(base)

            top = base[:K_TOP]                       # Top-24 必选（基线的前 24 块）
            pool = [r for r in ranked[K_TOP:POOL_HI]]
            gid = lambda r: (r[1], r[2] // 3, r[3] // 3)
            groups = sorted({gid(r) for r in pool})
            ge = {g: float(np.mean([r[0] for r in pool if gid(r) == g])) for g in groups}
            gname = {g: f"L{g[0]}_R{g[1]}_C{g[2]}" for g in groups}
            used_top = sum(b for _, _, b in top)

            prng = random.Random(500001 + int(idx))
            samples = []
            for s in range(args.samples):
                cand = pool[:]
                prng.shuffle(cand)                   # 平衡：每帧内随机置换，取前 12
                sel = list(top); used_s = used_top; chosen = []
                for r in cand:
                    if len(chosen) >= PICK_N:
                        break
                    b = cache[(r[1], r[2], r[3])][TAU_TAIL]
                    if used_s + b > args.budget:
                        continue
                    used_s += b; sel.append((r, TAU_TAIL, b)); chosen.append(r)
                if not chosen:
                    continue
                f1, tp, fp, fn, ngt = run_plan(sel)
                samples.append(dict(s=s, f1=f1, tp=tp, fp=fp, fn=fn, gt=ngt, used=int(used_s),
                                    k=len(sel), groups=[gname[g] for g in {gid(r) for r in chosen}]))
            frames.append(dict(frame=int(idx), base_f1=base_f1, base_tp=btp, base_fp=bfp, base_fn=bfn,
                               base_gt=bgt, base_k=len(base), base_used=int(used),
                               groups=[gname[g] for g in groups],
                               group_energy={gname[g]: ge[g] for g in groups},
                               samples=samples))
            with open(args.out, "w", encoding="utf-8") as fh:   # 每帧落盘，防丢
                json.dump(dict(start=args.start, frames=len(frames), samples=args.samples, data=frames),
                          fh, ensure_ascii=False)
            if (step + 1) % 2 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.1f}s/帧 剩余 {(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(dict(start=args.start, frames=len(frames), samples=args.samples, data=frames),
                  fh, ensure_ascii=False)
    print(f"\n完成 {len(frames)} 帧 → {args.out}  用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()

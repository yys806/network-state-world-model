#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.4：选块对照组（180 KB、τ=0.1，与能量前缀同块数）

回答一个问题：能量排序到底有没有用？
对照组：①随机选同块数；②选能量最低的同块数（最差块）；③均匀空间采样同块数。
与 budget_sweep 里 tau0.1_B180K（能量前缀 39 块、AP@0.5 32.70）对比。

每帧块数 k_t 取「能量前缀在该帧实际装下的块数」，保证三组与实验组块数完全一致。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
from opencood.utils import eval_utils                             # noqa: E402
import v2xvit_blockmask_v3 as BM                                  # noqa: E402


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


def expand_keep(keep, cells, H, W):
    k = torch.from_numpy(keep)
    k = k.repeat_interleave(cells, dim=1).repeat_interleave(cells, dim=2)
    return k[:, :H, :W].unsqueeze(0)


def rank(feat, cells):
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    out = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                out.append((float(blk.abs().mean()),
                            BM.block_bytes(blk, tau=0.1, header_bytes=8), l, bh, bw))
    out.sort(key=lambda t: -t[0])
    return out, nb_h, nb_w


def pick(ranked, L, nb_h, nb_w, k, mode, rng):
    keep = np.zeros((L, nb_h, nb_w), dtype=bool)
    keep[0, :, :] = True
    if mode == "energy":
        sel = ranked[:k]
    elif mode == "worst":
        sel = ranked[-k:] if k > 0 else []
    elif mode == "random":
        idx = rng.choice(len(ranked), size=min(k, len(ranked)), replace=False)
        sel = [ranked[i] for i in idx]
    elif mode == "uniform":
        # 空间均匀：在所有候选里按 (l,bh,bw) 均匀抽
        step = max(1, len(ranked) // max(1, k))
        sel = ranked[::step][:k]
    else:
        raise ValueError(mode)
    for e, nb, l, bh, bw in sel:
        keep[l, bh, bw] = True
    return keep, len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budget", type=int, default=184320)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", default="/root/ckpt/controls.json")
    args = ap.parse_args()

    pols = ["energy", "random", "worst", "uniform"]
    cfg = yu.load_yaml("/root/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/root/airv2x/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/root/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    idxs = list(range(0, len(ds), args.stride))[:args.frames]
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧，预算 {args.budget} B，τ={args.tau}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    cnt = {p: [] for p in pols}
    rng = np.random.default_rng(args.seed)

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, keep=None):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            BM.set_quant(tau=args.tau, bits=8, cells=args.cells)
            BM.set_blocks(expand_keep(keep, args.cells, Hf, Wf).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            run(batch)
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            ranked, nb_h, nb_w = rank(x, args.cells)
            L = x.shape[0]

            # 先算能量前缀装到预算为止的块数 k_t
            used, k_t = 0, 0
            for e, nb, l, bh, bw in ranked:
                if used + nb > args.budget:
                    break
                used += nb
                k_t += 1

            for p in pols:
                keep, n_sel = pick(ranked, L, nb_h, nb_w, k_t, p, rng)
                res = run(batch, keep=keep)
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                cnt[p].append(n_sel)

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)
    report = {}
    for p in pols:
        sp = f"/root/ckpt/c_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks_per_frame": round(float(np.mean(cnt[p])), 1)}
        print(f"  {p:8s} AP30/50/70={a} 块/帧={report[p]['blocks_per_frame']}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budget": args.budget, "tau": args.tau,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
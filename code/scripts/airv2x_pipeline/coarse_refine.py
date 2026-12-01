#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.5：复现「粗层 + 精修」基线（Dense Coverage 思路，arXiv 2609.29456，WACV 2027）

思想来源（据其摘要）：每辆车先发一张**覆盖全图的超低码率粗层**，剩余预算投给按重要性
选出的**高分辨率块**；接收端重建稠密 BEV 张量，零重训即可适配带宽。

本复现的等价实现（同一冻结 V2XViT、同一 24 格块、同一 8 B 头）：
  1. 全图所有远端块都用粗档 τ_c 截断 + INT8 量化（粗层，覆盖全图）；
  2. 剩余预算按能量降序给若干块用 τ=0（精细层）；
  3. 不做任何块丢弃（掩码全 1），粗层块仍参与注意力 —— 这正是它「覆盖」的语义。
粗档 τ_c 取 0.5 与 0.3 两档，看结论是否对粗档敏感。

对照：同一批 136 帧上，我们的「能量前缀 + 丢块」曲线来自 2.2.3（180 KB 32.70 等）。

用法：python coarse_refine.py --frames 136 --stride 8
"""
import argparse
import json
import os
import pickle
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
import v2xvit_blockmask_v4 as BM                                  # noqa: E402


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


def blocks_of(feat, cells):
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
                out.append((float(blk.abs().mean()), l, bh, bw, blk))
    return out, nb_h, nb_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="46080,92160,184320,368640,737280")
    ap.add_argument("--coarse-taus", default="0.5,0.3")
    ap.add_argument("--out", default="/root/ckpt/coarse_refine.json")
    ap.add_argument("--pickle", default="/root/ckpt/coarse_refine_tpfp.pkl")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    ctaus = [float(x) for x in args.coarse_taus.split(",")]
    pols = [f"cr_c{c}_B{b//1024}K" for c in ctaus for b in budgets]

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
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧，预算 {[b//1024 for b in budgets]} KB，"
          f"粗档 τ={ctaus}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map=None, keep_all=True):
        BM.clear_blocks()
        BM.clear_quant()
        if tau_map is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            BM.set_quant_map(tau_map, bits=8, cells=args.cells)
            if keep_all:
                L = tau_map.shape[0]
                nb_h, nb_w = tau_map.shape[1], tau_map.shape[2]
                k = np.ones((L, nb_h, nb_w), dtype=bool)
                k = torch.from_numpy(k).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
                k = k[:, :Hf, :Wf].unsqueeze(0).to(dev)
                BM.set_blocks(k)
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
            cand, nb_h, nb_w = blocks_of(x, args.cells)
            L = x.shape[0]
            grid = np.zeros((L, nb_h, nb_w), dtype=np.float32)
            grid[0, :, :] = 1.0           # ego 不量化，tau_map 只在 l>=1 生效

            for ct in ctaus:
                # 逐块字节：粗档与精细档各算一次
                b_c, b_f = {}, {}
                for e, l, bh, bw, blk in cand:
                    b_c[(l, bh, bw)] = BM.block_bytes(blk, tau=ct, header_bytes=8)
                    b_f[(l, bh, bw)] = BM.block_bytes(blk, tau=0.0, header_bytes=8)
                order = sorted(cand, key=lambda t: -t[0])
                for B in budgets:
                    used = sum(b_c.values())
                    sel = set()
                    for e, l, bh, bw, blk in order:
                        extra = b_f[(l, bh, bw)] - b_c[(l, bh, bw)]
                        if used + extra > B:
                            continue
                        used += extra
                        sel.add((l, bh, bw))
                    tm = grid.copy()
                    for l in range(1, L):
                        for bh in range(nb_h):
                            for bw in range(nb_w):
                                tm[l, bh, bw] = 0.0 if (l, bh, bw) in sel else ct
                    res = run(batch, tau_map=tm, keep_all=True)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"cr_c{ct}_B{B//1024}K"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    info[p].append({"used": int(used), "n_fine": len(sel),
                                    "n_blocks": len(cand)})

            if (step + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/cr_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = info[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "bytes_per_frame": int(np.mean([i["used"] for i in it])),
                     "fine_blocks": round(float(np.mean([i["n_fine"] for i in it])), 1),
                     "all_blocks": int(np.mean([i["n_blocks"] for i in it]))}
        print(f"  {p:16s} AP30/50/70={a} 用{report[p]['bytes_per_frame']:7d}B "
              f"精细块={report[p]['fine_blocks']:6.1f}/{report[p]['all_blocks']}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budgets": budgets, "coarse_taus": ctaus,
                   "results": report}, fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "stats": stats}, fh)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
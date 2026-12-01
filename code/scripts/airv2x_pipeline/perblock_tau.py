#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.2：逐块非均匀截断（GPT + Gemini 一致推荐的下一步）

背景：2.2.3/2.2.5 已证明「单一 τ」是粗糙的旋钮——它在低预算靠牺牲保真换深度、
      在高预算则白白损坏高能量块。两家都建议改成**按排名分档**：
      头部块保真（τ 小），中段块压狠（τ 大），尾部直接不传。

本脚本在 136 帧固定帧集上测 5 种分档方案（每帧预算 180 KB，另测 360 KB）：
  U1  均匀 τ=0.1（现有基线）
  S1  前 10 块 τ=0，其余 τ=0.25
  S2  前 15 块 τ=0，其余 τ=0.30
  S3  前 20 块 τ=0.05，其余 τ=0.20
  S4  前 30 块 τ=0.10，其余 τ=0.30
填装规则：按能量降序逐块放入，装不下就停（stop 规则）。

用法：python perblock_tau.py --frames 136 --stride 8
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
    ap.add_argument("--frames", type=int, default=136)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="184320,368640")
    ap.add_argument("--out", default="/root/ckpt/perblock.json")
    ap.add_argument("--pickle", default="/root/ckpt/perblock_tpfp.pkl")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    # (名字, [(截止排名, τ), ...])  排名从 1 开始，第 i 块落在第一个满足 rank<=cut 的档
    schemes = [
        ("U1_t0.1",   [(10 ** 9, 0.10)]),
        ("S1_10t0_r25", [(10, 0.0), (10 ** 9, 0.25)]),
        ("S2_15t0_r30", [(15, 0.0), (10 ** 9, 0.30)]),
        ("S3_20t05_r20", [(20, 0.05), (10 ** 9, 0.20)]),
        ("S4_30t10_r30", [(30, 0.10), (10 ** 9, 0.30)]),
    ]
    pols = [f"{name}_B{B//1024}K" for name, _ in schemes for B in budgets]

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
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧；预算 {[b//1024 for b in budgets]} KB；"
          f"方案 {[s[0] for s in schemes]}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map, keep_blocks):
        BM.clear_blocks()
        BM.clear_quant()
        Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
        BM.set_quant_map(tau_map, bits=8, cells=args.cells)
        kg = torch.from_numpy(keep_blocks).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
        BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks()
            BM.clear_quant()
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells
            ranked = slice_ranked(x, args.cells, nb_h, nb_w)

            for name, tiers in schemes:
                # 先把每块按档位算好字节（按档缓存，避免重复压缩）
                cache = {}
                assigned = []
                for i, (e, l, bh, bw, blk) in enumerate(ranked, start=1):
                    tau = next(t for cut, t in tiers if i <= cut)
                    key = tau
                    if key not in cache:
                        cache[key] = {}
                    b = BM.block_bytes(blk, tau=tau)
                    assigned.append((e, l, bh, bw, tau, b))
                for B in budgets:
                    tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                    tm[0, :, :] = 1.0
                    km = np.zeros((L, nb_h, nb_w), dtype=bool)
                    km[0, :, :] = True
                    used, n = 0, 0
                    for e, l, bh, bw, tau, b in assigned:
                        if used + b > B:
                            break
                        used += b
                        tm[l, bh, bw] = tau
                        km[l, bh, bw] = True
                        n += 1
                    res = run(batch, tm, km)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    p = f"{name}_B{B//1024}K"
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    info[p].append({"take": n, "used": int(used)})

            if (step + 1) % 10 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/pb_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        it = info[p]
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks": round(float(np.mean([i["take"] for i in it])), 1),
                     "used": int(np.mean([i["used"] for i in it]))}
        print(f"  {p:18s} AP30/50/70={a} 块/帧={report[p]['blocks']:5.1f} "
              f"用{report[p]['used']:7d}B", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budgets": budgets,
                   "schemes": [[n, t] for n, t in schemes], "results": report},
                  fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "stats": stats}, fh)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
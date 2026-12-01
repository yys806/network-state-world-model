#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.2.2（待 GPT/Gemini 放行后再跑）：等块数对照，判「多 6 块」还是「块不同」

2.2.0 发现：S01（τ=0.1 选出的块集，15.70%）比 S0（τ=0 选出，14.33%）只多 1.37 个百分点，
float 下 AP 却从 22.38 跳到 35.60。要分清是「块数」还是「块的构成」：

  A. S0 原样（N0 块）
  B. S01 截到 N0 块（按能量取前 N0，与 A 同块数、不同构成）
  C. S01 原样（N1 块）

判读：B ≈ A ⇒ 差异来自块数；B ≈ C ⇒ 差异来自构成（同一批块里换了几块就够）。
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


def energy_map(feat, cells):
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    e = np.zeros((L, nb_h, nb_w), dtype=np.float32)
    for l in range(L):
        for bh in range(nb_h):
            h0, h1 = bh * cells, min(H, (bh + 1) * cells)
            for bw in range(nb_w):
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                e[l, bh, bw] = float(feat[l, h0:h1, w0:w1, :].abs().mean())
    return e


def select(feat, cells, tau, budget, header_bytes=8):
    L, H, W, C = feat.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    cand = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                cand.append((float(blk.abs().mean()),
                             BM.block_bytes(blk, tau=tau, header_bytes=header_bytes),
                             l, bh, bw))
    cand.sort(key=lambda t: -t[0])
    used, keep, n = 0, np.zeros((L, nb_h, nb_w), dtype=bool), 0
    keep[0, :, :] = True
    for e, nb, l, bh, bw in cand:
        if used + nb > budget:
            continue
        used += nb
        keep[l, bh, bw] = True
        n += 1
    return keep, n


def cut_to_n(keep, emap, n):
    """把 keep 砍到只剩能量最高的 n 个远端块。"""
    L, nb_h, nb_w = keep.shape
    idx = [(emap[l, bh, bw], l, bh, bw)
           for l in range(1, L) for bh in range(nb_h) for bw in range(nb_w) if keep[l, bh, bw]]
    idx.sort(key=lambda t: -t[0])
    out = np.zeros_like(keep)
    out[0, :, :] = True
    for _, l, bh, bw in idx[:n]:
        out[l, bh, bw] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--stride", type=int, default=54)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/equalcount.json")
    args = ap.parse_args()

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
    pols = ["A_S0_float", "B_S01cut_float", "C_S01_float", "C_S01_q_t01"]
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    cnt = {p: 0 for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, keep=None, tau=None):
        BM.clear_blocks()
        BM.clear_quant()
        if keep is not None:
            Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
            if tau is not None:
                BM.set_quant(tau=tau, bits=8, cells=args.cells)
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

            keep0, n0 = select(x, args.cells, 0.0, args.budget)
            keep1, n1 = select(x, args.cells, 0.1, args.budget)
            emap = energy_map(x, args.cells)
            keepb = cut_to_n(keep1, emap, n0)

            for name, keep, tau in (("A_S0_float", keep0, None),
                                    ("B_S01cut_float", keepb, None),
                                    ("C_S01_float", keep1, None),
                                    ("C_S01_q_t01", keep1, 0.1)):
                res = run(batch, keep=keep, tau=tau)
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[name], th)
                cnt[name] += int(keep.sum()) - int(keep[0].sum())
            print(f"  {step+1}/{len(idxs)}  {time.time()-t0:.0f}s  n0={n0} n1={n1}", flush=True)

    report = {}
    for p in pols:
        sp = f"/root/ckpt/eq_{p}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "blocks_total": cnt[p], "blocks_per_frame": round(cnt[p] / len(idxs), 1)}
        print(f"  {p:16s} AP={a} 块/帧={cnt[p]/len(idxs):.1f}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": idxs, "results": report}, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()

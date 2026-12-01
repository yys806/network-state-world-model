#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按「能量降序」重算预算内块数 —— 与历史 AP 锚点口径对齐。

为什么必须重算（GPT 第三轮 Q5-4 指出，我核了源码确认）：
  历史质量曲线的策略代号 `l2:<r>` 定义在 cache/scratch/eval_blocks_v2.py 第 21 行：
      "l2:<r>  按块内特征平均绝对值取 top-k（沿用 v1 打分口径）"
  也就是**按能量降序取前 r**。
  所以「18.7% → AP 12.38」「31.4% → AP 35.21」里的百分比，是**能量前 r% 的块**。

  我之前报的「180 KB 装 680 块 = 30.2%」是按**字节升序**（最便宜优先）算的，
  那批块大多没有信息量，**与 AP 锚点不可比**，这个说法必须撤回。

本脚本对每个 τ 与块粒度，按**能量降序**累计字节直到装满 180 KB，
得到「能量优先时预算能装几块」，这才是能对着 AP 锚点说的覆盖率。
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                 # noqa: E402
from opencood.data_utils.datasets import build_dataset      # noqa: E402
from opencood.tools import train_utils                      # noqa: E402
import v2xvit_blockmask as BM                               # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def enc_int8_zlib(blk):
    a = float(blk.abs().max())
    if a == 0.0:
        return 4
    s = max(a / 127.0, 1e-8)
    q = (blk / s).round().clamp(-127, 127).to(torch.int8)
    return len(zlib.compress(q.contiguous().cpu().numpy().tobytes(), 6)) + 4


def truncate(blk, tau_rel):
    if tau_rel <= 0:
        return blk
    a = float(blk.abs().max())
    if a == 0.0:
        return blk
    out = blk.clone()
    out[out.abs() < tau_rel * a] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/energy_budget.json")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.val
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    taus = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    acc = {}      # (cells, tau) -> list of dict per frame
    idxs = list(range(args.start, min(len(ds), args.start + args.frames)))
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=lambda b: b[0])

    for i, raw in enumerate(loader):
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        with torch.no_grad():
            model(batch["ego"])
        feat = BM.last_feat()
        if feat is None:
            continue
        x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
        L, H, W, C = x.shape
        print(f"帧 {idxs[i]}", flush=True)
        for cells in (12, 24):
            nb_h = (H + cells - 1) // cells
            nb_w = (W + cells - 1) // cells
            blocks = []
            for l in range(L):
                if l == 0:
                    continue                        # 远端
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                        w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                        b = x[l, h0:h1, w0:w1, :]
                        if b.numel():
                            blocks.append(b)
            for tau in taus:
                sizes, energies = [], []
                for b in blocks:
                    tb = truncate(b, tau)
                    sizes.append(enc_int8_zlib(tb))
                    energies.append(float(tb.abs().mean()))
                sizes = np.array(sizes)
                energies = np.array(energies)
                # 能量降序累计字节
                order = np.argsort(-energies)
                cum = np.cumsum(sizes[order])
                take = int((cum <= args.budget).sum())
                # 对照：字节升序
                asc = np.sort(sizes)
                take_asc = int((np.cumsum(asc) <= args.budget).sum())
                rec = {"cells": cells, "tau": tau, "n_remote": len(blocks),
                       "total_bytes": int(sizes.sum()),
                       "median_bytes": int(np.median(sizes)),
                       "take_by_energy": take,
                       "pct_by_energy": round(take / len(blocks) * 100, 2),
                       "take_by_asc": take_asc,
                       "pct_by_asc": round(take_asc / len(blocks) * 100, 2),
                       "bytes_used_energy": int(cum[take - 1]) if take > 0 else 0}
                acc.setdefault((cells, tau), []).append(rec)
        del batch, feat
        torch.cuda.empty_cache()

    out = {"frames": len(idxs), "budget": args.budget, "taus": taus, "results": {}}
    print("\n" + "=" * 96)
    print(f"{'粒度':>4} {'τ':>6} {'单帧远端MB':>11} {'中位块B':>9} "
          f"{'能量优先块':>10} {'占比%':>7} {'字节优先块':>10} {'占比%':>7}")
    print("-" * 96)
    for (cells, tau), recs in sorted(acc.items()):
        mb = np.mean([r["total_bytes"] for r in recs]) / 1e6
        med = int(np.median([r["median_bytes"] for r in recs]))
        te = np.mean([r["take_by_energy"] for r in recs])
        pe = np.mean([r["pct_by_energy"] for r in recs])
        ta = np.mean([r["take_by_asc"] for r in recs])
        pa = np.mean([r["pct_by_asc"] for r in recs])
        key = f"{cells}c_tau{tau}"
        out["results"][key] = {"mb_per_frame": round(float(mb), 3),
                               "median_bytes": med,
                               "take_by_energy": round(float(te), 1),
                               "pct_by_energy": round(float(pe), 2),
                               "take_by_asc": round(float(ta), 1),
                               "pct_by_asc": round(float(pa), 2)}
        print(f"{cells:>4} {tau:>6.2f} {mb:>11.2f} {med:>9d} "
              f"{te:>10.0f} {pe:>7.1f} {ta:>10.0f} {pa:>7.1f}")
    print("=" * 96)

    # AP 锚点对照（l2 口径 = 按块内均值取前 r）
    anchors = [(12.38, 18.7), (24.95, 22.9), (35.21, 31.4), (41.36, 40.0),
               (39.43, 57.1), (40.43, 74.3), (37.82, 100.0)]
    print("\n历史 AP 锚点（l2 = 按块内均值取前 r）：")
    for a, r in anchors:
        print(f"  保留 {r:5.1f}% → AP@0.5 = {a:5.2f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
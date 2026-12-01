#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.1.25b 字节粒度探针：同一个 BEV 特征，按 24×24（19.2m）与 12×12（9.6m）两种粒度
分别做 INT8+zlib，量真实字节，并与 180,000 B/帧预算对账。
"""
import argparse
import json
import sys
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
import v2xvit_blockmask as BM                                     # noqa: E402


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


def q_int8(t):
    scale = t.abs().amax().clamp(min=1e-8) / 127.0
    return (t / scale).round().clamp(-127, 127).to(torch.int8)


def comp_bytes(t):
    q = q_int8(t.contiguous()).cpu().numpy().tobytes()
    return len(zlib.compress(q, 6)) + 4


def measure(x, cells):
    """x: (L,H,W,C) → 逐 (源, token) 的字节与能量。每个源各自压缩（物理正确：各车压自己的块）"""
    L, H, W, C = x.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    rec = []
    for l in range(L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = x[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                e = float(blk.abs().mean())
                nb = comp_bytes(blk)
                rec.append({"energy": e, "bytes": nb, "n_cells": (h1 - h0) * (w1 - w0)})
    return {"nb_h": nb_h, "nb_w": nb_w, "per_source": nb_h * nb_w,
            "n_sources": L, "total": nb_h * nb_w * L, "recs": rec}


def summ(m, budget=180000):
    bs = [r["bytes"] for r in m["recs"]]
    med = float(np.median(bs))
    out = {
        "cells": m["cells"], "side_m": m["cells"] * 0.8,
        "nb_h": m["nb_h"], "nb_w": m["nb_w"],
        "per_source": m["per_source"], "n_sources": m["n_sources"],
        "total_tokens": m["total"],
        "bytes_median": med,
        "bytes_p10": float(np.percentile(bs, 10)),
        "bytes_p90": float(np.percentile(bs, 90)),
        "bytes_max": float(max(bs)),
        "full_frame_MB": round(sum(bs) / 1e6, 2),
    }
    out["budget"] = {
        "budget_bytes": budget,
        "tokens_by_median": int(budget / med) if med else 0,
        "fraction_by_median": round((budget / med) / m["total"] * 100, 2) if med else 0,
        "tokens_by_p10": int(budget / out["bytes_p10"]) if out["bytes_p10"] else 0,
        "fraction_by_p10": round((budget / out["bytes_p10"]) / m["total"] * 100, 2)
        if out["bytes_p10"] else 0,
    }
    # 预算只管上行：ego 本地不传，只有 (n_sources-1) 个远端源要传
    remote_total = m["per_source"] * max(1, m["n_sources"] - 1)
    n_aff = int(budget / med) if med else 0
    out["budget_remote_only"] = {
        "remote_sources": m["n_sources"] - 1,
        "remote_tokens_total": remote_total,
        "tokens_affordable": n_aff,
        "fraction_of_remote_pct": round(n_aff / remote_total * 100, 2) if remote_total else 0,
        "bytes_if_all_remote_MB": round(sum(
            r["bytes"] for r in m["recs"]) * (m["n_sources"] - 1) / m["n_sources"] / 1e6, 2),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/probe_bytes.json")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = "/mnt/data/airv2x/train"
    cfg["validate_dir"] = "/mnt/data/airv2x/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    idxs = list(range(0, len(ds), args.stride))[:args.frames]
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=lambda b: b[0])
    acc = {24: [], 12: []}
    for i, raw in enumerate(loader):
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        with torch.no_grad():
            model(batch["ego"])
        feat = BM.last_feat()
        if feat is None:
            continue
        x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()   # (L,H,W,C)
        print(f"  帧 {i+1}/{len(idxs)} idx={idxs[i]} feat={tuple(feat.shape)} x={tuple(x.shape)}",
              flush=True)
        for cells in (24, 12):
            m = measure(x, cells)
            m["cells"] = cells
            acc[cells].append(m)

    out = {"frames": len(idxs), "feat_note": "已剔除末尾 3 维 prior_encoding", "results": {}}
    for cells, ms in acc.items():
        if not ms:
            continue
        merged = {"cells": cells, "nb_h": ms[0]["nb_h"], "nb_w": ms[0]["nb_w"],
                  "per_source": ms[0]["per_source"], "n_sources": ms[0]["n_sources"],
                  "total": ms[0]["total"],
                  "recs": [r for m in ms for r in m["recs"]]}
        out["results"][f"{cells}cells"] = summ(merged, args.budget)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\n=== 结果 ===")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

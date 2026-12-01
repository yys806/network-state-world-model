#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.1.25 吞吐与字节探针。

回答三个问题：
1. 单帧一次完整前向要多久？（决定采样本量）
2. 单帧时间里「骨干（PointPillar）」与「融合注意层（V2XTEncoder）」各占多少？
   —— 块掩码作用在融合注意层内部，所以每次干预都必须重跑融合层；
      但如果骨干能缓存，重复干预就只花融合层那份时间。
3. 19.2 米 token 经 INT8+zlib 压缩后真实多少字节？高/中/低能量差多少？

token 口径：19.2 米 = 24 个特征格（格距 0.8 米），即 24×24 格；
特征图 H×W 下每源 token 网格 = ceil(H/24) × ceil(W/24)（实测 5×15 = 75，与项目口径吻合）。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
import v2xvit_blockmask as BM                                     # noqa: E402

TOKEN_CELLS = 24          # 19.2 m / 0.8 m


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--root", default="/mnt/data/airv2x/train")
    ap.add_argument("--val", default="/mnt/data/airv2x/val")
    ap.add_argument("--out", default="/root/ckpt/probe_thr.json")
    args = ap.parse_args()

    t0 = time.time()
    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"权重：缺失 {len(miss)}，多余 {len(unexp)}", flush=True)
    setup_s = time.time() - t0

    BM.install()

    # ---- 给融合注意层单独计时 ----
    from opencood.models.v2xvit_modules import v2xvit_basic as VB
    ACC = {"enc_s": 0.0, "enc_calls": 0}
    _patched = VB.V2XTEncoder.forward

    def timed_encoder(self, *a, **kw):
        torch.cuda.synchronize()
        s = time.perf_counter()
        out = _patched(self, *a, **kw)
        torch.cuda.synchronize()
        ACC["enc_s"] += time.perf_counter() - s
        ACC["enc_calls"] += 1
        return out

    VB.V2XTEncoder.forward = timed_encoder

    total = len(ds)
    idxs = list(range(0, total, args.stride))[:args.frames]
    print(f"总帧数 {total}，本次 {len(idxs)} 帧（stride={args.stride}）", flush=True)

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        prefetch_factor=2 if args.workers else None,
                        collate_fn=lambda b: b[0])

    fwd_s, enc_s, load_s = [], [], []
    feat_shape = None
    byte_rows = []

    for i, raw in enumerate(loader):
        tl = time.perf_counter()
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        load_s.append(time.perf_counter() - tl)

        ACC["enc_s"] = 0.0
        ACC["enc_calls"] = 0
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            model(batch["ego"])
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        fwd_s.append(dt)
        enc_s.append(ACC["enc_s"])

        feat = BM.last_feat()
        if feat is not None and feat_shape is None:
            feat_shape = tuple(feat.shape)

        # ---- token 字节（只在第 warmup 帧之后采一次，省时间）----
        if feat is not None and i >= args.warmup and len(byte_rows) < 3:
            print(f"  [调试] feat.shape={tuple(feat.shape)}", flush=True)
            x = feat[..., :-3] if feat.shape[-1] > 3 else feat      # (B,L,H,W,C)
            H, W = x.shape[2], x.shape[3]
            nb_h = (H + TOKEN_CELLS - 1) // TOKEN_CELLS
            nb_w = (W + TOKEN_CELLS - 1) // TOKEN_CELLS
            rec = []
            for bh in range(nb_h):
                for bw in range(nb_w):
                    h0, h1 = bh * TOKEN_CELLS, min(H, (bh + 1) * TOKEN_CELLS)
                    w0, w1 = bw * TOKEN_CELLS, min(W, (bh + 1) * TOKEN_CELLS)
                    blk = x[0, :, h0:h1, w0:w1, :]                  # (L,h,w,C)
                    if blk.numel() == 0 or blk.shape[-1] == 0:
                        continue
                    e = float(blk.abs().mean())
                    if e <= 0:
                        continue
                    nb = BM.block_bytes(blk[0])
                    rec.append({"bh": bh, "bw": bw, "energy": e, "bytes": nb,
                                "n_cells": (h1 - h0) * (w1 - w0)})
            if rec:
                byte_rows.append({
                    "frame": int(idxs[i]), "nb_h": nb_h, "nb_w": nb_w,
                    "tokens_per_source": nb_h * nb_w, "records": rec})
            print(f"  字节采样 frame={idxs[i]}：{len(rec)} 个 token", flush=True)

        print(f"  帧 {i+1}/{len(idxs)} idx={idxs[i]}  前向 {dt:.3f}s  融合层 {ACC['enc_s']:.3f}s"
              f"  载入 {load_s[-1]:.3f}s", flush=True)

    warm = min(args.warmup, len(fwd_s) - 1) if len(fwd_s) > 1 else 0
    f = np.array(fwd_s[warm:]) if len(fwd_s) > warm else np.array(fwd_s)
    e = np.array(enc_s[warm:]) if len(enc_s) > warm else np.array(enc_s)
    out = {
        "setup_s": setup_s,
        "samples": len(fwd_s),
        "warmup_skipped": int(warm),
        "forward_s": {"mean": float(f.mean()), "median": float(np.median(f)),
                      "p10": float(np.percentile(f, 10)), "p90": float(np.percentile(f, 90))},
        "fusion_enc_s": {"mean": float(e.mean()), "median": float(np.median(e))},
        "backbone_plus_heads_s": {"mean": float((f - e).mean())},
        "data_load_s": {"mean": float(np.mean(load_s))},
        "feat_shape": feat_shape,
    }
    if byte_rows and byte_rows[0]["records"]:
        recs = byte_rows[0]["records"]
        recs_sorted = sorted(recs, key=lambda r: r["energy"])
        n = len(recs_sorted)
        lo = recs_sorted[:max(1, n // 3)]
        mid = recs_sorted[n // 3: 2 * n // 3] or recs_sorted[:1]
        hi = recs_sorted[-max(1, n // 3):]
        med = lambda xs, k: float(np.median([r[k] for r in xs]))     # noqa: E731
        out["token_bytes"] = {
            "tokens_per_source": byte_rows[0]["tokens_per_source"],
            "nb_h": byte_rows[0]["nb_h"], "nb_w": byte_rows[0]["nb_w"],
            "n_sampled": n,
            "low_energy": {"bytes_median": med(lo, "bytes"), "energy": med(lo, "energy")},
            "mid_energy": {"bytes_median": med(mid, "bytes"), "energy": med(mid, "energy")},
            "high_energy": {"bytes_median": med(hi, "bytes"), "energy": med(hi, "energy")},
            "all_bytes_median": med(recs, "bytes"),
            "all_bytes_p10": float(np.percentile([r["bytes"] for r in recs], 10)),
            "all_bytes_p90": float(np.percentile([r["bytes"] for r in recs], 90)),
        }
        # 每帧预算 180,000 B 能装多少 token（按中位字节）
        per_tok = out["token_bytes"]["all_bytes_median"]
        out["budget_fit"] = {
            "budget_bytes": 180000,
            "tokens_by_median_bytes": int(180000 / per_tok) if per_tok else 0,
            "sources": feat_shape[1] if feat_shape else None,
            "total_tokens_all_sources": (byte_rows[0]["tokens_per_source"]
                                         * (feat_shape[1] if feat_shape else 1)),
        }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\n=== 结果 ===")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n落盘 {args.out}")


if __name__ == "__main__":
    main()

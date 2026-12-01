#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""编码效率对比探针 v4（Gemini 第三轮会的两条质疑，10 分钟可验）

要验的三件事：

【A】底噪截断能省多少（Gemini：「最容易捡的便宜没捡」）
    97.5% 元素是零，但只有 14.3% 的块全零 ⇒ 大量块里只有几个微弱非零值（BN 偏置/卷积边界）。
    对 |x| < τ 硬置零，看全零块比例和总字节怎么变。τ 按块内 max 的相对比例扫。

【B】当前编码是不是还不如裸 COO（Gemini：「每非零元素占 5.6 B，COO 只要 4 B」）
    每块 36,864 元素，97.5% 为零 ⇒ 约 922 个非零。current = INT8+zlib+4B头。
    COO = uint16 索引(2B) + int8 值(1B) + 每块头(scale 4B) = 3 B/非零 + 头。
    若 COO 更小，说明我们的序列化有大量固定开销，换编码立刻收益。

【C】块粒度：12 格 vs 24 格（Gemini：24 格总字节少 20%，180 KB 装的高能量块多 2.5 倍）

输出：一张对比表 + JSON，不依赖检测器（纯编码层，秒级）。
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


# ---------- 三种编码 ----------
def enc_int8_zlib(blk):
    """当前方案：INT8 量化 + zlib，4 B 头存 scale。"""
    a = float(blk.abs().max())
    if a == 0.0:
        return 4
    s = max(a / 127.0, 1e-8)
    q = (blk / s).round().clamp(-127, 127).to(torch.int8)
    return len(zlib.compress(q.contiguous().cpu().numpy().tobytes(), 6)) + 4


def enc_coo(blk):
    """裸 COO：uint16 线性索引 + int8 值 + 4 B 头（scale）+ 2 B 头（非零个数）。"""
    a = float(blk.abs().max())
    if a == 0.0:
        return 4
    s = max(a / 127.0, 1e-8)
    q = (blk / s).round().clamp(-127, 127).to(torch.int8)
    flat = q.reshape(-1)
    idx = torch.nonzero(flat != 0, as_tuple=False).reshape(-1)
    n = int(idx.numel())
    if n == 0:
        return 6
    nbytes = 2 * n + 1 * n + 4 + 2          # uint16 索引 + int8 值 + scale + 计数
    return nbytes


def enc_coo_zlib(blk):
    """COO + zlib（索引和值分别压，索引有局部性）。"""
    a = float(blk.abs().max())
    if a == 0.0:
        return 4
    s = max(a / 127.0, 1e-8)
    q = (blk / s).round().clamp(-127, 127).to(torch.int8)
    flat = q.reshape(-1)
    idx = torch.nonzero(flat != 0, as_tuple=True)[0]
    n = int(idx.numel())
    if n == 0:
        return 6
    ic = idx.cpu()
    ib = ic.to(torch.int32).numpy().astype("<u2").tobytes() if n < 65536 else ic.numpy().astype("<u4").tobytes()
    vb = flat.cpu()[ic].numpy().tobytes()
    return len(zlib.compress(ib, 6)) + len(zlib.compress(vb, 6)) + 6


ENCODERS = {
    "int8_zlib": enc_int8_zlib,
    "coo": enc_coo,
    "coo_zlib": enc_coo_zlib,
}


def truncate(blk, tau_rel):
    """相对阈值截断：|x| < tau_rel * max|x| 的值置零。"""
    if tau_rel <= 0:
        return blk
    a = float(blk.abs().max())
    if a == 0.0:
        return blk
    thr = tau_rel * a
    out = blk.clone()
    out[out.abs() < thr] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/probe_enc.json")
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

    taus = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    rows = []          # 每帧每粒度每τ每编码 的汇总
    idxs = list(range(args.start, min(len(ds), args.start + args.frames)))
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=lambda b: b[0])

    acc = {}           # key: (cells, tau, enc) -> [总字节, 全零块数, 总块数, 各块字节]
    for i, raw in enumerate(loader):
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        with torch.no_grad():
            model(batch["ego"])
        feat = BM.last_feat()
        if feat is None:
            continue
        x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()   # (L,H,W,C)
        L, H, W, C = x.shape
        print(f"帧 {idxs[i]}: {tuple(x.shape)}", flush=True)
        for cells in (12, 24):
            nb_h = (H + cells - 1) // cells
            nb_w = (W + cells - 1) // cells
            blocks = []
            for l in range(L):
                if l == 0:
                    continue                       # 只算远端（ego 不传）
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                        w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                        blk = x[l, h0:h1, w0:w1, :]
                        if blk.numel():
                            blocks.append(blk)
            for tau in taus:
                tb = [truncate(b, tau) for b in blocks]
                nz = sum(1 for b in tb if float(b.abs().max()) == 0.0)
                for enc_name, fn in ENCODERS.items():
                    sizes = [fn(b) for b in tb]
                    key = (cells, tau, enc_name)
                    a = acc.setdefault(key, {"bytes": 0, "empty": 0, "n": 0, "sizes": []})
                    a["bytes"] += int(sum(sizes))
                    a["empty"] += int(nz)
                    a["n"] += len(sizes)
                    a["sizes"].extend(sizes)
        del batch, feat
        torch.cuda.empty_cache()

    out = {"frames": len(idxs), "budget": args.budget, "taus": taus,
           "encoders": list(ENCODERS), "results": {}}
    print("\n" + "=" * 100)
    print(f"{'粒度':>5} {'τ':>6} {'编码':>10} {'单帧远端MB':>11} {'全零块%':>8} "
          f"{'180KB装块':>10} {'占比%':>7}")
    print("-" * 100)
    best = None
    for (cells, tau, enc), a in sorted(acc.items()):
        nf = max(1, len(idxs))
        mb = a["bytes"] / nf / 1e6
        empty_pct = a["empty"] / max(1, a["n"]) * 100
        sizes = np.array(a["sizes"])
        order = np.argsort(-sizes)          # 能量优先不好算，这里按字节降序近似
        # 真实按字节升序装最多
        asc = np.sort(sizes)
        cum = np.cumsum(asc)
        take = int((cum <= args.budget).sum())
        pct = take / max(1, len(sizes)) * 100
        rec = {"cells": cells, "tau": tau, "enc": enc, "mb_per_frame": round(mb, 3),
               "empty_pct": round(empty_pct, 1), "take_by_asc": take,
               "pct_by_asc": round(pct, 2),
               "median_bytes": int(np.median(sizes))}
        out["results"][f"{cells}c_tau{tau}_{enc}"] = rec
        print(f"{cells:>5} {tau:>6.2f} {enc:>10} {mb:>11.2f} {empty_pct:>8.1f} "
              f"{take:>10} {pct:>7.1f}")
        if best is None or mb < best["mb_per_frame"]:
            best = rec
    print("=" * 100)
    out["best_by_bytes"] = best
    print(f"最小单帧字节：{best}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
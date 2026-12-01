#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计：S0 与 S01 两个选块集合到底是什么关系（回应 Gemini 第 1 轮 Q5-1 的排序矛盾质疑）

只做几何与集合运算，不评测。20 帧，每帧打印：
  n0=|S0|, n1=|S01|, |S0∩S01|, |S0 - S01|, |cut(S01→n0)|, 以及两者是否互为子集
另外报告块字节的方差（Gemini 说块间字节方差极大）。
"""
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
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
    byts = np.array([c[1] for c in cand])
    return keep, n, {"n_cand": len(cand), "med_b": int(np.median(byts)),
                     "p95_b": int(np.percentile(byts, 95)), "max_b": int(byts.max())}


def cut_to_n(keep, emap, n):
    L, nb_h, nb_w = keep.shape
    idx = [(emap[l, bh, bw], l, bh, bw)
           for l in range(1, L) for bh in range(nb_h) for bw in range(nb_w) if keep[l, bh, bw]]
    idx.sort(key=lambda t: -t[0])
    out = np.zeros_like(keep)
    out[0, :, :] = True
    for _, l, bh, bw in idx[:n]:
        out[l, bh, bw] = True
    return out


def emap_of(feat, cells):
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


def main():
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

    idxs = list(range(0, len(ds), 54))[:20]
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])
    rows = []
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()

            k0, n0, b0 = select(x, 24, 0.0, 180000)
            k1, n1, b1 = select(x, 24, 0.1, 180000)
            em = emap_of(x, 24)
            cut = cut_to_n(k1, em, n0)

            s0 = set(map(tuple, np.argwhere(k0))) - {(0, bh, bw) for bh in range(k0.shape[1]) for bw in range(k0.shape[2])}
            s1 = set(map(tuple, np.argwhere(k1))) - {(0, bh, bw) for bh in range(k1.shape[1]) for bw in range(k1.shape[2])}
            ncut = int(cut.sum()) - int(cut[0].sum())
            rows.append({"idx": int(idx), "n0": int(n0), "n1": int(n1),
                         "inter": len(s0 & s1), "s0_minus_s1": len(s0 - s1),
                         "s1_minus_s0": len(s1 - s0), "ncut": ncut,
                         "s0_subset_s1": len(s0 - s1) == 0,
                         "bytes_tau0": b0, "bytes_tau01": b1})
            print(f"  {step+1}/20 idx={idx} n0={n0} n1={n1} 交={len(s0&s1)} "
                  f"S0唯={len(s0-s1)} S1唯={len(s1-s0)} cut={ncut} "
                  f"中位块字节 τ0={b0['med_b']} τ01={b1['med_b']} p95={b0['p95_b']}/{b1['p95_b']}",
                  flush=True)

    with open("/root/ckpt/audit_sets.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print("\n汇总：")
    print("  n0 均值", round(float(np.mean([r['n0'] for r in rows])), 1),
          " n1 均值", round(float(np.mean([r['n1'] for r in rows])), 1))
    print("  S0 是 S01 子集的帧数：", sum(r['s0_subset_s1'] for r in rows), "/", len(rows))
    print("  cut 均值", round(float(np.mean([r['ncut'] for r in rows])), 1),
          "（若 ≠ n0 均值说明 cut_to_n 与计数不一致）")


if __name__ == "__main__":
    main()
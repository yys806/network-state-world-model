#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""粗层最低能压到多少字节：τ × 位宽 的字节探针（5 帧）

目的：Dense Coverage 的「全图粗层」要在 180 KB 预算里只占一部分（例如 30%），
      即 450 块合计 ≤ 54 KB、均块 ≤ 120 B。这里实测各 (τ, bits) 组合下全图块的总字节。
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

    idxs = list(range(0, len(ds), 200))[:6]
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=4, collate_fn=lambda b: b[0])
    combos = [(t, b) for t in (0.5, 0.6, 0.7, 0.8, 0.9) for b in (8, 4)]
    acc = {f"tau{t}_b{b}": [] for t, b in combos}
    blocks = 0
    with torch.no_grad():
        for idx, raw in loader:
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            cells = 24
            nb_h = (H + cells - 1) // cells
            nb_w = (W + cells - 1) // cells
            bl = []
            for l in range(1, L):
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                        w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                        bl.append(x[l, h0:h1, w0:w1, :])
            blocks = len(bl)
            for t, b in combos:
                tot = sum(BM.block_bytes(k, tau=t, header_bytes=8, bits=b) for k in bl)
                acc[f"tau{t}_b{b}"].append(tot)

    print(f"每帧远端块数 {blocks}")
    out = {}
    for k, v in acc.items():
        out[k] = {"total_bytes_mean": int(np.mean(v)), "per_block": int(np.mean(v) / blocks)}
        print(f"  {k:12s} 全图粗层 {np.mean(v)/1024:7.1f} KB/帧  均块 {np.mean(v)/blocks:6.1f} B")
    json.dump(out, open("/root/ckpt/coarse_probe.json", "w"), indent=1)
    print("\n预算参考：180 KB 的 30% = 54 KB；450 块均块需 ≤ 120 B")


if __name__ == "__main__":
    main()
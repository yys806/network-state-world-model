#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""字节口径审计：逐块 zlib vs 整帧统一熵编码

动机：25 小时前所有字节账都是「每块单独 zlib + 8 B 头」。
     但 450 个 24×24×256 的块逐块压缩，每次都要重建 zlib 字典，头部开销 450×8=3.6 KB，
     且小块压缩率极低。真实链路更可能整帧一次性熵编码。
     本脚本对比三种口径，给出真实可压到多少：
       A 逐块 zlib + 8 B 头（现行口径）
       B 整帧拼成一个 int8 张量统一 zlib，块索引单独存
       C 整帧统一 zlib + 稀疏坐标编码（只存非零元素位置和值）
对 τ ∈ {0, 0.1, 0.5, 0.7, 0.9} 各测一次。
"""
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


def quant_int8(t, tau, bits=8):
    a = float(t.abs().max())
    if a == 0:
        return np.zeros(t.shape, dtype=np.int8)
    levels = float(2 ** (bits - 1) - 1)
    scale = max(a / levels, 1e-8)
    if tau > 0:
        t = torch.where(t.abs() < tau * a, torch.zeros_like(t), t)
    return (t / scale).round().clamp(-levels, levels).to(torch.int8).cpu().numpy()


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
    taus = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    res = {f"tau{t}": {"A_perblock": [], "B_frame": [], "C_sparse": []} for t in taus}
    nblk = 0
    cells = 24

    with torch.no_grad():
        for idx, raw in loader:
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nb_h = (H + cells - 1) // cells
            nb_w = (W + cells - 1) // cells
            blks = []
            for l in range(1, L):
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                        w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                        k = x[l, h0:h1, w0:w1, :]
                        if k.numel():
                            pad_h = cells - k.shape[0]
                            pad_w = cells - k.shape[1]
                            if pad_h or pad_w:
                                k = torch.nn.functional.pad(k, (0, 0, 0, pad_w, 0, pad_h))
                            blks.append(k)
            nblk = len(blks)

            for t in taus:
                # A：逐块
                A = sum(BM.block_bytes(k, tau=t, header_bytes=8) for k in blks)
                # B：整帧拼一起
                q = np.stack([quant_int8(k, t) for k in blks])            # (nb, c, c, C)
                Bf = len(zlib.compress(q.tobytes(), 6))
                # C：稀疏坐标（只存非零位置 + 值），位置用 3 B（<2^24）
                flat = q.reshape(len(blks), -1)
                nz = np.nonzero(flat)
                cnt = len(nz[0])
                Cs = cnt * (3 + 1)
                res[f"tau{t}"]["A_perblock"].append(A)
                res[f"tau{t}"]["B_frame"].append(Bf)
                res[f"tau{t}"]["C_sparse"].append(Cs)

    print(f"每帧远端块数 {nblk}\n")
    print(f"{'τ':>5} | {'A 逐块':>12} | {'B 整帧zlib':>12} | {'C 稀疏坐标':>12} | 非零占比")
    out = {}
    for t in taus:
        a = np.mean(res[f"tau{t}"]["A_perblock"])
        b = np.mean(res[f"tau{t}"]["B_frame"])
        c = np.mean(res[f"tau{t}"]["C_sparse"])
        f32 = nblk * cells * cells * 256
        nzr = c / f32
        out[f"tau{t}"] = {"A": int(a), "B": int(b), "C": int(c), "nonzero_ratio": round(nzr, 4)}
        print(f"{t:5.1f} | {a/1024:9.1f} KB | {b/1024:9.1f} KB | {c/1024:9.1f} KB | {nzr*100:5.2f}%")
    json.dump(out, open("/root/ckpt/byte_audit.json", "w"), indent=1)
    print("\n预算参考：180 KB/帧；54 KB = 180 KB 的 30%")


if __name__ == "__main__":
    main()
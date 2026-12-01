#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1：查 l2 的增益是不是来自「整源丢弃」。

做法：对每帧、每个远端智能体，用同一套 l2 打分口径算出它在 r=0.3 下被保留多少块，
再按「该智能体到 ego 的距离」分档汇总，看是否出现「越远保留越少、远处整源归零」。

需要模型前向拿特征，所以不能纯离线。只跑少量帧（默认 60 帧）即可定性。
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402
import v2xvit_blockmask as BM                          # noqa: E402

BLOCK = 12


def to_dev(d, dev):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = to_dev(v, dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--out", default="/root/ckpt/agent_energy.json")
    ap.add_argument("--root", default="/mnt/data/airv2x/train")
    ap.add_argument("--val", default="/mnt/data/airv2x/val")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    n = min(args.frames, len(ds))
    rows = []
    with torch.no_grad():
        for i in range(n):
            batch = ds.collate_batch_test([ds[i]])
            batch["ego"] = to_dev(batch["ego"], dev)
            model(batch["ego"])
            feat = BM.last_feat()
            BM.clear_blocks()
            B, L, H, W, _ = feat.shape
            nb_h, nb_w = (H + BLOCK - 1) // BLOCK, (W + BLOCK - 1) // BLOCK
            k = max(1, int(round(nb_h * nb_w * args.ratio)))
            f = feat[..., :256].abs().mean(dim=-1)

            # 每个智能体的总能量 + 每块能量 + 前 k 块能量占比
            for li in range(1, L):
                blk_e = torch.zeros(nb_h, nb_w, device=feat.device)
                for a in range(nb_h):
                    for b_ in range(nb_w):
                        sh = slice(a * BLOCK, min((a + 1) * BLOCK, H))
                        sw = slice(b_ * BLOCK, min((b_ + 1) * BLOCK, W))
                        blk_e[a, b_] = f[0, li, sh, sw].mean()
                flat = blk_e.reshape(-1)
                top = torch.topk(flat, k).indices
                total = float(flat.sum())
                kept = float(flat[top].sum())
                n_nonzero_kept = int((flat[top] > 0).sum())
                rows.append({
                    "frame": i,
                    "agent": li,
                    "total_energy": total,
                    "kept_energy": kept,
                    "kept_ratio_of_energy": kept / total if total > 0 else 0.0,
                    "n_blocks_nonzero_kept": n_nonzero_kept,
                    "k": k,
                })
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{n}", flush=True)

    with open(args.out, "w") as f:
        json.dump(rows, f)

    # 汇总：按总能量分位看保留率
    rows.sort(key=lambda r: r["total_energy"])
    print(f"\n共 {len(rows)} 个（帧, 智能体）样本，k={rows[0]['k']} 块/智能体")
    print("\n按该智能体总能量从低到高五分位：")
    q = len(rows) // 5
    for j in range(5):
        seg = rows[j * q:(j + 1) * q] if j < 4 else rows[4 * q:]
        if not seg:
            continue
        avg_kept = sum(r["kept_ratio_of_energy"] for r in seg) / len(seg)
        zero_kept = sum(1 for r in seg if r["kept_energy"] == 0) / len(seg)
        print(f"  Q{j+1}（能量 {seg[0]['total_energy']:.2e} ~ {seg[-1]['total_energy']:.2e}）"
              f"  平均保留能量占比 {avg_kept*100:5.1f}%  整源丢光比例 {zero_kept*100:5.1f}%")


if __name__ == "__main__":
    main()
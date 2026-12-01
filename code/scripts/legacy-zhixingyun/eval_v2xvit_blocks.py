#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.0：在 V2XViT 上跑带块掩码的评测。

policy:
  full   不设掩码（等价原模型）——用来复现 37.86 这道门
  ego    把所有远端智能体的块全部屏蔽（下界）
  rand:<比例>  按比例随机保留块（固定种子）
  l2:<比例>    按块特征 L2 范数保留
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
import opencood.utils.eval_utils as eval_utils        # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402
import v2xvit_blockmask as BM                          # noqa: E402

BLOCK = 12   # 块边长（特征格）。BEV 是 100x352，0.8 m/格 → 12 格 = 9.6 m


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


def blocks_of(H, W, b):
    return (H + b - 1) // b, (W + b - 1) // b


def policy_mask(policy, feat, rng):
    """按策略返回 (B,L,H,W) 布尔掩码；返回 None 表示不施加掩码。"""
    if policy == "full":
        return None
    B, L, H, W = feat.shape[:4]
    nb_h, nb_w = blocks_of(H, W, BLOCK)
    total = nb_h * nb_w
    if policy == "ego":
        m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool)
        m[:, 0] = True          # L 维第 0 个是 ego
        return m.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)[:, :, :H, :W]
    kind, ratio = policy.split(":")
    ratio = float(ratio)
    k = max(1, int(round(total * ratio)))
    m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool)
    m[:, 0] = True          # ego 是本地接收端，自己的特征不经过传输，永远全保留
    if kind == "rand":
        ids = rng.sample(range(total), k)
        sel = {(i // nb_w, i % nb_w) for i in ids}
    elif kind == "l2":
        # 按块特征 L2 范数，对每个远端 (b,l) 各自排序取前 k
        f = feat[..., :256]
        for b in range(B):
            for l in range(1, L):        # 跳过 ego
                scores = []
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        blk = f[b, l, bh * BLOCK:(bh + 1) * BLOCK, bw * BLOCK:(bw + 1) * BLOCK]
                        scores.append((float(blk.abs().mean()), bh, bw))
                scores.sort(reverse=True)
                for _, bh, bw in scores[:k]:
                    m[b, l, bh, bw] = True
        return m.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)[:, :, :H, :W]
    else:
        raise ValueError(policy)
    for bh, bw in sel:
        if bh < nb_h and bw < nb_w:
            m[:, 1:, bh, bw] = True      # 只对远端智能体生效，ego 不动
    return m.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)[:, :, :H, :W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--policy", default="full")
    ap.add_argument("--frames", type=int, default=0, help="0 = 全量")
    ap.add_argument("--seed", type=int, default=0)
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
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"权重：缺失 {len(missing)}，多余 {len(unexpected)}", flush=True)
    assert len(missing) == 0 and len(unexpected) == 0

    BM.install()
    rng = random.Random(args.seed)
    n = len(ds) if args.frames <= 0 else min(args.frames, len(ds))
    print(f"策略 {args.policy}，帧数 {n}/{len(ds)}", flush=True)

    save_path = f"/root/ckpt/eval_tmp_{args.policy.replace(':', '_')}"
    os.makedirs(save_path, exist_ok=True)
    stat = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
    n_pred = 0
    n_blk_kept = 0
    n_blk_tot = 0
    t0 = time.time()

    with torch.no_grad():
        for i in range(n):
            batch = ds.collate_batch_test([ds[i]])
            batch["ego"] = to_dev(batch["ego"], dev)

            BM.clear_blocks()
            if args.policy == "full":
                # 全传不需要探测特征，直接一次前向，省一半时间
                out = model(batch["ego"])
            else:
                model(batch["ego"])          # 先空跑一次拿特征形状
                feat = BM.last_feat()
                keep = policy_mask(args.policy, feat, rng) if feat is not None else None
                if keep is not None:
                    n_blk_kept += int(keep.sum().item())
                    n_blk_tot += int(keep[0].numel())
                    BM.set_blocks(keep)
                out = model(batch["ego"])
            BM.clear_blocks()

            r = ds.post_process(batch, {"ego": out})
            pred_box, pred_score = r[0], r[1]
            gt_box = r[4] if len(r) >= 5 else r[3]
            if pred_box is not None and len(pred_box) > 0:
                n_pred += len(pred_box)
            for th in (0.3, 0.5, 0.7):
                eval_utils.caluclate_tp_fp(pred_box, pred_score, gt_box, stat, th)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{n}  {(time.time()-t0)/(i+1):.2f}s/帧", flush=True)

    res = eval_utils.eval_final_results(stat, save_path)
    vals = list(res) if isinstance(res, (tuple, list)) else [res]
    aps = [v for v in vals if isinstance(v, (int, float))]
    if len(aps) >= 9:
        a = (aps[0], aps[3], aps[6])
    else:
        a = (aps[0], aps[1], aps[2])
    scale = 1.0 if max(a) > 1.0 else 100.0
    print(f"\n=== RESULT policy={args.policy} frames={n} "
          f"AP@0.3={a[0]*scale:.4f} AP@0.5={a[1]*scale:.4f} AP@0.7={a[2]*scale:.4f} ===",
          flush=True)
    print(f"平均预测框 {n_pred/max(n,1):.1f}/帧，用时 {time.time()-t0:.0f}s", flush=True)
    if n_blk_tot:
        print(f"保留块比例 {n_blk_kept/n_blk_tot*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
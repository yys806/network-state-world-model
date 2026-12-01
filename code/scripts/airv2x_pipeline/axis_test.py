#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""坐标映射穷举校验：把「框坐标 → 特征网格」的几种候选映射全试一遍，
看哪一种让真值框中心稳定落在高能量格上。

为什么要做：肉眼看图只能看出「不对齐」，看不出「怎么不对」。
BEV 特征网格有 4 个自由度容易搞错：①哪一维是 X ②哪一维是 Y ③符号是否翻转 ④stride 用在哪一维。
把它们全排列，用「框中心所在格的能量分位」当评分——正确映射应该显著高于 50。

注意：BEV 特征能量未必严格在目标中心取峰，所以不追求接近 100；
但正确映射必须**明显高于随机**（随机期望 50），错误映射会低于 50 或接近随机。
"""
import argparse
import itertools
import json
import os
import sys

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


def get_gt(batch_ego):
    boxes = batch_ego.get("object_bbx_center")
    mask = batch_ego.get("object_bbx_mask")
    if boxes is None:
        return np.zeros((0, 7))
    b = boxes[0] if boxes.dim() == 3 else boxes
    if mask is not None:
        m = mask[0] if mask.dim() == 2 else mask
        b = b[m.bool()]
    return b.detach().cpu().numpy()


def score_mapping(energy, boxes, rng, Hf, Wf, stride, mode):
    """mode 决定 col/row 怎么由 (x,y) 算出来。返回 (平均分位, 命中数)。"""
    x_min, y_min, _, x_max, y_max, _ = rng
    W_grid, H_grid = 704, 200            # 原始网格（未降采样）
    pct, hits = [], 0
    flat = energy.reshape(-1)
    for b in boxes:
        x, y = float(b[0]), float(b[1])
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            continue
        u = (x - x_min) / (x_max - x_min)      # 0..1 沿 X
        v = (y - y_min) / (y_max - y_min)      # 0..1 沿 Y
        if mode == "Wx_Hy":                    # W↔X, H↔Y（OpenCOOD 常规）
            col, row = u * Wf, v * Hf
        elif mode == "Wy_Hx":                  # 轴互换
            col, row = v * Wf, u * Hf
        elif mode == "Wx_Hy_flipy":            # Y 轴翻转
            col, row = u * Wf, (1 - v) * Hf
        elif mode == "Wx_Hy_flipx":            # X 轴翻转
            col, row = (1 - u) * Wf, v * Hf
        elif mode == "Wx_Hy_flipxy":
            col, row = (1 - u) * Wf, (1 - v) * Hf
        else:
            raise ValueError(mode)
        r, c = int(row), int(col)
        if not (0 <= r < Hf and 0 <= c < Wf):
            continue
        hits += 1
        val = energy[r, c]
        pct.append(float((flat < val).mean() * 100))
    if not pct:
        return None, 0
    return float(np.mean(pct)), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--frames", type=int, default=3, help="取几帧做统计（越多越稳）")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="/root/ckpt/axis_test.json")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.val
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    a = (cfg.get("postprocess") or {}).get("anchor_args") or {}
    rng = list(a.get("cav_lidar_range"))
    stride = int(a.get("feature_stride", 2))

    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    modes = ["Wx_Hy", "Wy_Hx", "Wx_Hy_flipy", "Wx_Hy_flipx", "Wx_Hy_flipxy"]
    acc = {m: [] for m in modes}
    n_hits = {m: 0 for m in modes}
    n_boxes = 0

    idxs = list(range(args.start, min(len(ds), args.start + args.frames)))
    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=lambda b: b[0])
    for i, raw in enumerate(loader):
        batch = ds.collate_batch_test([raw])
        gt = get_gt(batch["ego"])
        n_boxes += len(gt)
        batch["ego"] = to_dev(batch["ego"], dev)
        with torch.no_grad():
            model(batch["ego"])
        feat = BM.last_feat()
        if feat is None:
            continue
        x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
        # 用多源取最大，覆盖面更全
        energy = x.abs().mean(dim=-1).max(dim=0).values.cpu().numpy()
        Hf, Wf = energy.shape
        print(f"帧 {idxs[i]}: 特征 {Hf}×{Wf}，真值 {len(gt)}", flush=True)
        for m in modes:
            s, h = score_mapping(energy, gt, rng, Hf, Wf, stride, m)
            if s is not None:
                acc[m].append(s)
                n_hits[m] += h
        del batch, feat
        torch.cuda.empty_cache()

    out = {"frames": len(idxs), "boxes_total": n_boxes,
           "feat_HW": [int(Hf), int(Wf)], "modes": {}}
    print("\n=== 各映射的平均能量分位（越高越好，50 = 随机）===")
    for m in modes:
        if acc[m]:
            mean = float(np.mean(acc[m]))
            out["modes"][m] = {"mean_pct": round(mean, 2),
                               "hits": n_hits[m],
                               "per_frame": [round(v, 1) for v in acc[m]]}
            flag = "  <== 最佳" if mean == max(
                float(np.mean(acc[k])) for k in modes if acc[k]) else ""
            print(f"  {m:16s} {mean:6.2f}  (命中 {n_hits[m]}){flag}")
    best = max(out["modes"].items(), key=lambda kv: kv[1]["mean_pct"]) if out["modes"] else None
    out["best"] = best[0] if best else None
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n最佳映射: {out['best']}")
    print(f"结果: {args.out}")


if __name__ == "__main__":
    main()
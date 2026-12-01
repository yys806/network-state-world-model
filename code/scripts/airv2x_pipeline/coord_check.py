#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""坐标系核验：把 3D 真值框投影到 BEV 特征网格，叠能量热力图出图。

为什么必须做这一步（GPT 与 Gemini 会诊共同要求）：
  块级统计（哪些块有目标、字节效率、残差）全部依赖「特征网格 ↔ 世界/自车坐标」的对应关系。
  这个对应关系一旦错半个格子，后面所有「有目标块 vs 空块」的结论都是错的。
  所以先用肉眼确认：框落在特征高亮处，且框的大小与格子尺度相符。

网格参数（从 config 实测读到的）：
  cav_lidar_range = [-140.8, -40, -3, 140.8, 40, 1]
  anchor H=200, W=704, feature_stride=2  →  特征 H=100, W=352
  即：W 方向对应 X（281.6 m / 704 = 0.4 m/格），H 方向对应 Y（80 m / 200 = 0.4 m/格）

输出：一张 PNG，左图能量热力图 + 框中心，右图放大局部。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402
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


def get_gt_boxes(batch_ego):
    """返回 (N,7) 的框（ego 系，米）与对应掩码。取不到返回空。"""
    try:
        boxes = batch_ego.get("object_bbx_center")
        mask = batch_ego.get("object_bbx_mask")
        if boxes is None:
            return np.zeros((0, 7))
        b = boxes[0] if boxes.dim() == 3 else boxes
        if mask is not None:
            m = mask[0] if mask.dim() == 2 else mask
            b = b[m.bool()]
        return b.detach().cpu().numpy()
    except Exception as e:                                     # noqa: BLE001
        print(f"  [warn] 取真值失败: {type(e).__name__}: {str(e)[:60]}", flush=True)
        return np.zeros((0, 7))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="/root/ckpt/coord_check.png")
    ap.add_argument("--json", default="/root/ckpt/coord_check.json")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.val
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)

    # 网格参数（实测从 config 读）
    a = (cfg.get("postprocess") or {}).get("anchor_args") or {}
    rng = list(a.get("cav_lidar_range"))
    H, W = int(a.get("H")), int(a.get("W"))
    stride = int(a.get("feature_stride", 2))
    x_min, y_min, _, x_max, y_max, _ = rng
    res_x = (x_max - x_min) / W
    res_y = (y_max - y_min) / H
    print(f"网格: X[{x_min},{x_max}] {res_x:.3f} m/格 × {W} 列 | "
          f"Y[{y_min},{y_max}] {res_y:.3f} m/格 × {H} 行 | stride {stride}", flush=True)

    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    idx = args.start
    raw = ds[idx]
    batch = ds.collate_batch_test([raw])
    gt = get_gt_boxes(batch["ego"])
    print(f"帧 {idx}: 真值框 {len(gt)} 个", flush=True)

    batch["ego"] = to_dev(batch["ego"], dev)
    with torch.no_grad():
        model(batch["ego"])
    feat = BM.last_feat()
    if feat is None:
        print("[FATAL] 没拿到 BEV 特征", flush=True)
        sys.exit(1)
    x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()   # (L,Hf,Wf,C)
    L, Hf, Wf, C = x.shape
    print(f"特征: L={L} Hf={Hf} Wf={Wf} C={C}", flush=True)

    # 能量图：ego(第0源) 的逐格平均绝对值
    ego_energy = x[0].abs().mean(dim=-1).cpu().numpy()                  # (Hf, Wf)
    all_energy = x.abs().mean(dim=-1).max(dim=0).values.cpu().numpy()   # 多源取最大

    # 框中心 → 特征网格坐标
    cols, rows, keep = [], [], []
    for i, b in enumerate(gt):
        cx, cy = float(b[0]), float(b[1])
        if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
            continue
        col = (cx - x_min) / res_x / stride
        row = (cy - y_min) / res_y / stride
        if 0 <= col < Wf and 0 <= row < Hf:
            cols.append(col); rows.append(row); keep.append(i)
    print(f"落在网格内的框: {len(keep)} / {len(gt)}", flush=True)

    # 命中率：框中心所在格的能量分位
    hits = []
    for c, r in zip(cols, rows):
        v = float(ego_energy[int(r), int(c)])
        hits.append(v)
    flat = ego_energy.reshape(-1)
    pct = [round(float((flat < v).mean() * 100), 1) for v in hits] if hits else []
    print(f"框中心格的能量分位（越高说明越亮）: {pct[:20]}", flush=True)

    # 出图
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    for ax, img, title in ((axes[0], ego_energy, "ego 特征能量"),
                           (axes[1], all_energy, "多源取最大能量")):
        im = ax.imshow(img, origin="lower", aspect="auto", cmap="viridis")
        ax.scatter(cols, rows, s=60, facecolors="none", edgecolors="red",
                   linewidths=1.2, label=f"GT 框中心 ({len(cols)})")
        ax.set_title(f"{title} | {Hf}×{Wf} | 帧 {idx}")
        ax.set_xlabel("W 方向 (X 轴, 0.8 m/特征格)")
        ax.set_ylabel("H 方向 (Y 轴, 0.8 m/特征格)")
        ax.legend(loc="upper right")
        plt.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print(f"图已存: {args.out}", flush=True)

    info = {
        "frame": idx, "grid": {"H": H, "W": W, "stride": stride,
                               "cav_lidar_range": rng,
                               "res_x_m": res_x, "res_y_m": res_y},
        "feat_shape": [L, Hf, Wf, C],
        "gt_boxes": int(len(gt)), "gt_in_grid": int(len(cols)),
        "hit_energy_pct": pct,
        "note": "框中心格的能量分位若普遍偏低，说明网格对应关系错了",
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    print(f"摘要: {args.json}")


if __name__ == "__main__":
    main()

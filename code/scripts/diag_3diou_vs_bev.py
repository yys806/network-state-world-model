# -*- coding: utf-8 -*-
"""
诊断：3D AP 从 0.84 掉到 0.05，是真实的还是坐标约定问题？

检查：
  1. GT 框与预测框的 z 中心分布（有没有系统偏移）
  2. 同一对框的 BEV IoU vs 3D IoU
  3. 高度 extent 是否匹配
只跑前 2 帧，快。
"""
import argparse
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils, inference_utils
from opencood.data_utils.datasets import build_dataset
from opencood.utils import common_utils, iou3d_utils

parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', required=True)
parser.add_argument('--fusion_method', default='intermediate')
parser.add_argument('--n', type=int, default=2)
opt = parser.parse_args()

hypes = yaml_utils.load_yaml(None, opt)
ds = build_dataset(hypes, visualize=False, train=False, mode='test')
print(f"samples {len(ds)}")
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(opt.model_dir, model)
model.eval()

for i, batch in enumerate(dl):
    if i >= opt.n:
        break
    with torch.no_grad():
        pb, ps, gb, gid = inference_utils.inference_intermediate_fusion(
            batch, model, ds)
    pred = common_utils.torch_tensor_to_numpy(pb)
    score = common_utils.torch_tensor_to_numpy(ps)
    gt = common_utils.torch_tensor_to_numpy(gb)
    print(f"\n=== 帧 {i}：预测 {len(pred)} 个，GT {len(gt)} 个 ===")

    def zstats(a, name):
        if a is None or len(a) == 0:
            print(f"  {name}: 空")
            return
        zc = a[:, :, 2]
        zmin, zmax = zc.min(axis=1), zc.max(axis=1)
        h = zmax - zmin
        print(f"  {name}: z 中心 中位 {np.median((zmin+zmax)/2):.2f} "
              f"[{((zmin+zmax)/2).min():.2f}, {((zmin+zmax)/2).max():.2f}] | "
              f"高度 中位 {np.median(h):.2f} [{h.min():.2f}, {h.max():.2f}]")
    zstats(pred, "预测")
    zstats(gt, "GT  ")

    if pred is None or len(pred) == 0 or len(gt) == 0:
        continue

    # 对每个 GT 找 BEV IoU 最高的预测，比较 3D IoU
    bev = common_utils.compute_iou(
        common_utils.convert_format(pred)[0] if pred.ndim == 3 else None,
        list(common_utils.convert_format(gt))) if False else None

    det_polys = list(common_utils.convert_format(pred))
    gt_polys = list(common_utils.convert_format(gt))
    M3 = iou3d_utils.iou3d_matrix(pred, gt)

    print(f"\n  {'GT':>3} | {'BEV IoU':>8} {'3D IoU':>8} | z中心差 | 高度比")
    hits = 0
    for j in range(min(len(gt), 12)):
        ious_bev = [float(common_utils.compute_iou(dp, [gt_polys[j]])[0]) for dp in det_polys]
        k = int(np.argmax(ious_bev))
        b = ious_bev[k]
        t3 = float(M3[k, j])
        dz = float((pred[k][:, 2].min()+pred[k][:, 2].max())/2 - (gt[j][:, 2].min()+gt[j][:, 2].max())/2)
        hp = float(pred[k][:, 2].max()-pred[k][:, 2].min())
        hg = float(gt[j][:, 2].max()-gt[j][:, 2].min())
        if b > 0.5:
            hits += 1
        print(f"  {j:>3} | {b:>8.3f} {t3:>8.3f} | {dz:>7.2f} | {hp/max(hg,1e-6):>6.2f}")
    print(f"\n  BEV>0.5 的 GT 数 {hits}/{min(len(gt),12)}")

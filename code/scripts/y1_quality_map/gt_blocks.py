# -*- coding: utf-8 -*-
"""预筛：把每帧 GT 框映射到块网格，存每块覆盖的 GT 数（纯 CPU，不跑模型）"""
import argparse, json, sys
import numpy as np

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="400:499")
ap.add_argument("--out", default="/home/ubuntu/gt_blocks.json")
a = ap.parse_args()
lo, hi = [int(x) for x in a.frames.split(":")]

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)

NBH, NBW, CELL = 5, 15, 24
BLK = 24 * 0.8      # 19.2 m
X0, Y0 = -140.8, -40.0

out = []
for idx in range(lo, hi + 1):
    e = ds[idx]["ego"]
    bb = np.asarray(e["object_bbx_center"], dtype=float)
    mask = np.asarray(e["object_bbx_mask"]).reshape(-1).astype(bool)
    if bb.ndim == 1:
        bb = bb.reshape(1, -1)
    bb = bb[mask[:len(bb)]] if mask.shape[0] == bb.shape[0] else bb
    cells = []
    for b in bb:
        x, y = float(b[0]), float(b[1])
        j = int((x - X0) // BLK); i = int((y - Y0) // BLK)
        if 0 <= i < NBH and 0 <= j < NBW:
            cells.append((i, j))
    # 每块覆盖的 GT 数（6 层共用同一空间网格）
    cnt = np.zeros((NBH, NBW), dtype=int)
    for (i, j) in cells:
        cnt[i, j] += 1
    out.append(dict(frame=idx, gt_total=len(cells), gt_ij=[[int(i), int(j)] for i, j in cells],
                    cnt=cnt.tolist()))
    if (idx - lo) % 20 == 0:
        print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} GT {len(cells)}", flush=True)

json.dump(dict(rows=out), open(a.out, "w"))
print(f"完成 {len(out)} 帧 → {a.out}", flush=True)

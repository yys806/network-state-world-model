#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1 诊断：把 1223 帧的逐帧预测与 GT 全部落盘，用来查「前 300 帧全传只有 22.75、
全量却是 37.85」这 15 点差距到底是数据难度还是评测 bug。

为什么必须落盘：AP 是跨帧汇总的全局指标，只在切片上重算才能把「同一批预测」切成不同帧集比较。
重新跑一次 300 帧会引入推理路径差异，无法区分是数据问题还是路径问题。

产出（JSON，体积约几 MB）：
  {
    "policy": ..., "frames": [...], "records": [
       {"frame_idx", "frame_id", "n_gt", "n_pred",
        "pred_box", "pred_score", "gt_box"}
    ]
  }
其中 frame_id 取数据集的真实键（时间戳目录名），不是循环下标——用来核对两次运行拿到的是不是同一帧。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402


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


def as_list(x):
    if x is None:
        return []
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return []
    return a.tolist()


def frame_id_of(ds, i):
    """尽量取真实的时间戳键，取不到就退回下标。"""
    try:
        for attr in ("scenario_database", "scenario_database_test"):
            db = getattr(ds, attr, None)
            if db is None:
                continue
            # AirV2X 的 dataset 通常用 len_record/索引 组合定位，这里只做尽力而为
        # 常见字段：ds.frame_ids / ds.timestamps / ds.scenario_index
        for attr in ("frame_ids", "timestamps", "ts_list"):
            v = getattr(ds, attr, None)
            if v is not None and len(v) > i:
                return str(v[i])
    except Exception:  # noqa: BLE001
        pass
    return f"idx{i}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--frames", type=int, default=0, help="0 = 全量")
    ap.add_argument("--out", default="/root/ckpt/diag_full_1223.json")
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

    n = len(ds) if args.frames <= 0 else min(args.frames, len(ds))
    print(f"总帧数 {len(ds)}，本次跑 {n}", flush=True)

    records = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            batch = ds.collate_batch_test([ds[i]])
            batch["ego"] = to_dev(batch["ego"], dev)
            out = model(batch["ego"])
            r = ds.post_process(batch, {"ego": out})
            pred_box, pred_score = r[0], r[1]
            gt_box = r[4] if len(r) >= 5 else r[3]
            pb, ps, gb = as_list(pred_box), as_list(pred_score), as_list(gt_box)
            records.append({
                "frame_idx": i,
                "frame_id": frame_id_of(ds, i),
                "n_gt": len(gb),
                "n_pred": len(pb),
                "pred_box": pb,
                "pred_score": ps,
                "gt_box": gb,
            })
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{n}  {(time.time()-t0)/(i+1):.2f}s/帧", flush=True)

    payload = {"cfg": args.cfg, "ckpt": args.ckpt, "frames": n,
               "elapsed_s": round(time.time() - t0, 1), "records": records}
    with open(args.out, "w") as f:
        json.dump(payload, f)
    ngt = sum(x["n_gt"] for x in records)
    npred = sum(x["n_pred"] for x in records)
    print(f"\n落盘 {args.out}：{n} 帧，GT 共 {ngt} 框，预测共 {npred} 框，"
          f"用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
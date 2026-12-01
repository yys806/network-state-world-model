#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在本地 val（1 个场景）上评测官方权重，拿到对标用的标尺分 S_val。

用法：
  python eval_official.py --cfg /root/ckpt/cobevt/config.yaml --ckpt /root/ckpt/cobevt/best.pth --limit 20
  python eval_official.py --cfg ... --ckpt ...            # 全量 1223 帧

为什么要自己写：官方 train.py 的验证只算 loss 不算 AP；inference_multi_scenario.py 走
test_dir 且依赖一个只对 test 布局成立的时间戳正则。这里直接走 post_process + eval_utils。
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
import opencood.utils.eval_utils as eval_utils        # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402


def initialize_result_stats():
    """与官方 inference_utils.initialize_result_stats 同构。"""
    return {"tp": [], "fp": [], "gt": 0, "score": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全量")
    ap.add_argument("--root", default="/mnt/data/airv2x/train")
    ap.add_argument("--val", default="/mnt/data/airv2x/val")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val

    print("构建 val 数据集 …", flush=True)
    t0 = time.time()
    ds = build_dataset(cfg, visualize=False, train=False)
    print(f"  样本数 {len(ds)}，耗时 {time.time()-t0:.1f}s", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg).to(dev).eval()

    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu")
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  加载权重：缺失 {len(missing)} 项，多余 {len(unexpected)} 项", flush=True)
        if len(missing) > 20:
            print("  [警告] 缺失项过多，可能权重与模型不匹配：", missing[:5], flush=True)

    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    stat = {th: initialize_result_stats() for th in (0.3, 0.5, 0.7)}
    n_pred = 0
    t0 = time.time()

    with torch.no_grad():
        for i in range(n):
            batch = ds.collate_batch_test([ds[i]])
            batch["ego"] = _to_device(batch["ego"], dev)
            out = model(batch["ego"])
            res = ds.post_process(batch, {"ego": out})
            # 官方 post_process 返回 7 项：
            # (pred_box, pred_score, pred_labels, pred_boxes3d, gt_box, gt_cls, gt_track)
            pred_box, pred_score = res[0], res[1]
            gt_box = res[4] if len(res) >= 5 else res[3]
            if pred_box is not None and len(pred_box) > 0:
                n_pred += len(pred_box)
            for th in (0.3, 0.5, 0.7):
                eval_utils.caluclate_tp_fp(pred_box, pred_score, gt_box, stat, th)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{n}  {(time.time()-t0)/(i+1):.2f}s/帧", flush=True)

    print(f"\n完成 {n} 帧，用时 {time.time()-t0:.0f}s，平均预测框数 {n_pred/max(n,1):.1f}", flush=True)
    try:
        res = eval_utils.eval_final_results(stat, "/root/ckpt/eval_tmp")
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        # eval_final_results 返回 (ap_30, mrec_30, mpre_30, ap_50, ...) 或 (ap_30, ap_50, ap_70)
        aps = [v for v in vals if isinstance(v, (int, float))]
        if len(aps) >= 9:
            ap30, ap50, ap70 = aps[0], aps[3], aps[6]
        else:
            ap30, ap50, ap70 = aps[0], aps[1], aps[2]
        scale = 1.0 if max(ap30, ap50, ap70) > 1.0 else 100.0
        print("\n=== 本场景标尺分 S_val ===", flush=True)
        print(f"  AP@0.3 = {ap30*scale:.2f}   AP@0.5 = {ap50*scale:.2f}   AP@0.7 = {ap70*scale:.2f}", flush=True)
    except Exception as e:                                          # noqa: BLE001
        print("AP 计算失败:", e, flush=True)


def _to_device(d, dev):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = _to_device(v, dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    main()

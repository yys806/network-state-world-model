# -*- coding: utf-8 -*-
"""S7.6（2.0.6）：时效分块复查——复用 p_s6_datalevel 的点云层延迟实现。

臂：ref / drone_d1ns / drone_d2ns / drone_d3ns（ns = 不补偿，1.9.6 §十一 的口径）
帧段：200–399（200 帧），预热 5 帧（d3 需要 195 起的历史）
产物：逐帧 tp/fp 落盘 + 20 帧块 AP + 与 ref 的块级差值。
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
from collections import deque

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
import opencood.utils.eval_utils as eval_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

_spec = importlib.util.spec_from_file_location("p6", "/home/ubuntu/p_s6_datalevel.py")
p6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p6)

THS = (0.3, 0.5, 0.7)


def new_stats():
    return {th: {"tp": [], "fp": [], "gt": 0} for th in THS}


def ap_of(st, th):
    if st["gt"] == 0 or not st["tp"]:
        return 0.0
    tp = [t for f in st["tp"] for t in f]
    fp = [f for fr in st["fp"] for f in fr]
    if not tp:
        return 0.0
    c = 0
    for i, v in enumerate(fp):
        fp[i] += c; c += v
    c = 0
    for i, v in enumerate(tp):
        tp[i] += c; c += v
    rec = [t / st["gt"] for t in tp]
    prec = [t / (f + t) for t, f in zip(tp, fp)]
    rec = [0.0] + rec + [1.0]; prec = [0.0] + prec + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)) if rec[i] != rec[i - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--arms", default="ref,drone_d1ns,drone_d2ns,drone_d3ns")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    model = train_utils.create_model(cfg).to("cuda").eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)

    arms = args.arms.split(",")
    warm = max(0, args.warmup)
    lo = max(0, args.start - warm)
    hi = min(1223, args.start + args.frames)
    frames = list(range(lo, hi))
    rec = {a: {} for a in arms}   # arm -> frame -> {tp,fp,gt}
    hist = deque(maxlen=6)
    os.makedirs("/home/ubuntu/ckpt/s76", exist_ok=True)

    for fi, idx in enumerate(frames):
        cur_raw = ds[idx]
        olds = {k: hist[-k] for k in range(1, len(hist) + 1)} if hist else {}
        counting = idx >= args.start
        for a in arms:
            cur = copy.deepcopy(cur_raw)
            p6.apply_arm(ds, cur, olds, a)
            batch = ds.collate_batch_test([cur])
            batch["ego"] = p6.to_dev(batch["ego"], "cuda")
            with torch.no_grad():
                o = model(batch["ego"])
            res = ds.post_process(batch, {"ego": o})
            gtf = res[4] if len(res) >= 5 else res[3]
            if not counting:
                continue
            st = new_stats()
            for th in THS:
                eval_utils.caluclate_tp_fp(res[0], res[1], gtf, st, th)
            rec[a][idx] = {f"AP{int(th*100)}": st[th] for th in THS}
        hist.append(cur_raw)
        if (fi + 1) % 20 == 0:
            print(f"[{fi+1}/{len(frames)}] frame {idx}", flush=True)

    # 汇总 + 20 帧块
    idxs = sorted(rec[arms[0]].keys())
    def merged(a, sub, th):
        st = {"tp": [], "fp": [], "gt": 0}
        for i in sub:
            d = rec[a][i][f"AP{int(th*100)}"]
            st["tp"].append(d["tp"]); st["fp"].append(d["fp"]); st["gt"] += d["gt"]
        return ap_of(st, th)

    out = {"arms": {}, "blocks": {}, "frames": [idxs[0], idxs[-1], len(idxs)]}
    for a in arms:
        out["arms"][a] = {f"AP{int(th*100)}": round(100 * merged(a, idxs, th), 3) for th in THS}

    blocks = [idxs[i:i + 20] for i in range(0, len(idxs), 20)]
    for bi, b in enumerate(blocks):
        row = {"frames": [b[0], b[-1]]}
        for a in arms:
            row[a] = round(100 * merged(a, b, 0.5), 3)
        row["delta_vs_ref"] = {a: round(row[a] - row["ref"], 3) for a in arms if a != "ref"}
        out["blocks"][f"b{bi}"] = row
        print(bi, row, flush=True)

    def dump_arr(a, th, key="tp"):
        # 2026-12-10 修正：原实现 tp/fp 都读 "tp"（GPT 审出），云端那版 npz 的 fp 字段无效，复算前需重生成
        return np.array([np.array(rec[a][i][f"AP{int(th*100)}"][key], dtype=object) for i in idxs], dtype=object)

    np.savez_compressed("/home/ubuntu/ckpt/s76/age_frames.npz",
                        **{f"{a}_tp50": dump_arr(a, 0.5, "tp") for a in arms},
                        **{f"{a}_fp50": dump_arr(a, 0.5, "fp") for a in arms},
                        **{f"{a}_gt": np.array([rec[a][i]["AP50"]["gt"] for i in idxs]) for a in arms},
                        frames=np.array(idxs))
    with open("/home/ubuntu/ckpt/s76/age_blocks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["arms"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

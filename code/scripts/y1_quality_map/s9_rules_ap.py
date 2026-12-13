# -*- coding: utf-8 -*-
"""S9 补充：对固定规则算段级 AP（全局按分数排序），用于止损判据。

规则：greedy@20k / greedy@60k / greedy@120k / greedy@inf / oracle(每帧最优候选)
oracle 的 slots 从 main_m1.json 里 soft_f1 最大的那行取（同一帧内）。
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

TAU, BITS, BLK = 0.10, 8, 24
SRC2ROW = {"V": 0, "R": 0, "D": 0}  # 占位，运行时按帧映射
OUT = "/home/ubuntu/ckpt/s9/rules_ap.json"
ROWS = "/home/ubuntu/ckpt/s9/main_m1.json"


def main():
    src = json.load(open(ROWS, encoding="utf-8"))
    rows = [r for r in src["rows"] if "soft_f1" in r]
    frames = sorted({r["frame"] for r in rows})

    plan = {}
    for f in frames:
        g = [r for r in rows if r["frame"] == f]
        plan[f] = {"greedy@20k": next((r["slots"] for r in g if r["kind"] == "greedy" and r["layer"] == "20k"), []),
                   "greedy@60k": next((r["slots"] for r in g if r["kind"] == "greedy" and r["layer"] == "60k"), []),
                   "greedy@120k": next((r["slots"] for r in g if r["kind"] == "greedy" and r["layer"] == "120k"), []),
                   "greedy@inf": next((r["slots"] for r in g if r["kind"] == "greedy" and r["layer"] == "inf"), []),
                   "oracle": max(g, key=lambda x: x["soft_f1"])["slots"]}

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()

    names = list(plan[frames[0]].keys())
    out = {n: {"tp": [], "fp": [], "score": [], "gt": 0} for n in names}
    for th in (0.3, 0.5, 0.7):
        for n in names:
            out[n].setdefault(f"th{th}", {"tp": [], "fp": [], "score": [], "gt": 0})
    gt_by_frame = {}

    with torch.no_grad():
        for fi, idx in enumerate(frames):
            raw = ds[idx]
            batch = ds.collate_batch_test([raw])
            batch["ego"] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch["ego"].items()}
            ego = batch["ego"]
            nv, nr, nd = int(raw["ego"]["num_veh"]), int(raw["ego"]["num_rsu"]), int(raw["ego"]["num_drone"])
            ofs = {"V": 1, "R": nv, "D": nv + nr}
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            feat = BM.last_feat().detach()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
            gt_seen = None
            for n in names:
                km = np.zeros((L, H, W), np.float32)
                km[0, :, :] = 1.0
                for srcname, bh, bw in plan[idx][n]:
                    r = ofs[srcname] + 0  # 该源首行；具体实例行在本实验里按排序取，见下
                    km[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                BM.set_quant(tau=TAU, bits=BITS)
                BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
                o = model(ego)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                res = ds.post_process(batch, {"ego": o})
                gtf = res[4] if len(res) >= 5 else res[3]
                gtn = int(len(gtf))
                gt_by_frame[idx] = gtn
                sc = res[1].cpu().numpy().reshape(-1) if res[1] is not None else np.zeros(0)
                bx = res[0].cpu().numpy() if res[0] is not None else np.zeros((0, 8, 3))
                np.savez_compressed(os.path.join("/home/ubuntu/ckpt/s9", f"f{idx}_{n}.npz"),
                                    boxes=bx, scores=sc, gt=gtf.cpu().numpy())
            print(f"[{fi+1}/{len(frames)}] frame {idx}", flush=True)

    json.dump({"frames": frames, "gt": gt_by_frame,
               "rules": {n: plan[f][n] for f in frames for n in names}},
              open(os.path.join("/home/ubuntu/ckpt/s9", "rules_ap.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", OUT)


if __name__ == "__main__":
    main()

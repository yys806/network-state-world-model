# -*- coding: utf-8 -*-
"""S9 补充：固定规则与 oracle 的段级 AP（逐帧存 boxes/scores/gt，本地算全局排序 AP）。

规则来自 main_m2.json 的 slots（含确切行号 r）：greedy@20k/60k/120k/inf + oracle(每帧 soft_f1 最大者)。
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
OUTDIR = "/home/ubuntu/ckpt/s9/rules"
ROWS = "/home/ubuntu/ckpt/s9/main_m2.json"


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


def main():
    src = json.load(open(ROWS, encoding="utf-8"))
    rows = [r for r in src["rows"] if "soft_f1" in r]
    frames = sorted({r["frame"] for r in rows})
    plan = {}
    for f in frames:
        g = [r for r in rows if r["frame"] == f]
        d = {}
        for L in ("20k", "60k", "120k", "inf"):
            d[f"greedy@{L}"] = next((r["slots"] for r in g if r["kind"] == "greedy" and r["layer"] == L), [])
        d["oracle"] = max(g, key=lambda x: x["soft_f1"])["slots"]
        plan[f] = d

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()
    os.makedirs(OUTDIR, exist_ok=True)
    names = list(plan[frames[0]].keys())

    with torch.no_grad():
        for fi, idx in enumerate(frames):
            raw = ds[idx]
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            feat = BM.last_feat().detach()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
            pack = {}
            for n in names:
                km = np.zeros((L, H, W), np.float32)
                km[0, :, :] = 1.0
                for _src, r, bh, bw in plan[idx][n]:
                    km[int(r), bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                BM.set_quant(tau=TAU, bits=BITS)
                BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
                o = model(ego)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                res = ds.post_process(batch, {"ego": o})
                gtf = res[4] if len(res) >= 5 else res[3]
                pack[f"{n}_boxes"] = res[0].cpu().numpy() if res[0] is not None else np.zeros((0, 8, 3))
                pack[f"{n}_scores"] = res[1].cpu().numpy().reshape(-1) if res[1] is not None else np.zeros(0)
                pack[f"{n}_gt"] = gtf.cpu().numpy()
            np.savez_compressed(os.path.join(OUTDIR, f"f{idx}.npz"), **pack)
            print(f"[{fi+1}/{len(frames)}] frame {idx}", flush=True)
    json.dump({"rules": names, "frames": frames}, open("/home/ubuntu/ckpt/s9/rules_meta.json", "w"))
    print("done")


if __name__ == "__main__":
    main()

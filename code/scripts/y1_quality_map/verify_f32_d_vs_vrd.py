# -*- coding: utf-8 -*-
"""S7.2 核验 B：F32 口径内 D vs VRD（固定 16 帧，量化/稀疏分离）。

四臂：
- VRD_f32：全部真实源可见 + float32（真·全传）
- D_f32  ：只无人机行 + float32（只改“谁能被看见”）
- D_q8   ：只无人机行 + 8bit/τ=0.05（与 S7.2 的 D@k75 同口径）
- VRD_q8 ：全部真实源 + 8bit/τ=0.05（与 S7.2 的 VRD@k75 同口径）

判读：若 D_f32 与 VRD_f32 的差距消失 → S7.2 的“加 V/R 掉分”来自量化路径；
若差距仍在 → 融合干扰是真实的。
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
import opencood.utils.eval_utils as eval_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

TAU = 0.05
BITS = 8
BLK = 24
FRAMES = list(range(200, 351, 10))  # 16 帧，跨 test 段
ARMS = ("VRD_f32", "D_f32", "V_f32", "R_f32", "D_q8", "VRD_q8")


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


def type_rows(ego):
    nv, nr, nd = int(ego["num_veh"]), int(ego["num_rsu"]), int(ego["num_drone"])
    return {"V": list(range(1, nv)), "R": list(range(nv, nv + nr)),
            "D": list(range(nv + nr, nv + nr + nd))}


def new_stats():
    return {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}


def main():
    torch.manual_seed(0); np.random.seed(0)
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    stats = {a: new_stats() for a in ARMS}
    per_frame = []
    for idx in FRAMES:
        raw = ds[idx]
        e = raw["ego"]
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        ego = batch["ego"]
        rl = int(ego["record_len"][0])
        tr = type_rows(e)
        rows_vrd = [r for r in tr["V"] + tr["R"] + tr["D"] if r < rl]
        rows_d = [r for r in tr["D"] if r < rl]

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            model(ego)
        feat = BM.last_feat().detach()
        L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
        nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK

        frame_ap = {"frame": idx, "rl": rl, "rows": {"V": tr["V"], "R": tr["R"], "D": tr["D"]}}
        for arm in ARMS:
            km = np.zeros((L, H, W), dtype=np.float32)
            km[0, :, :] = 1.0
            rows = rows_d if arm.startswith("D_") else rows_vrd
            if arm.startswith("V_"):
                rows = [r for r in tr["V"] if r < rl]
            elif arm.startswith("R_"):
                rows = [r for r in tr["R"] if r < rl]
            for r in rows:
                xf = feat[0, r, :, :, :-3]
                arr = []
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        t_ = xf[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK), :]
                        if t_.numel():
                            arr.append((float(t_.abs().mean()), bh, bw))
                arr.sort(key=lambda x: -x[0])
                for _, bh, bw in arr[:75]:
                    km[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            if arm.endswith("_q8"):
                BM.set_quant(tau=TAU, bits=BITS)
            BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
            with torch.no_grad():
                o = model(ego)
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            res = ds.post_process(batch, {"ego": o})
            gtf = res[4] if len(res) >= 5 else res[3]
            for th in (0.3, 0.5, 0.7):
                eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[arm], th)
            frame_ap[arm] = None
        print(f"[{idx}] rl={rl} V={tr['V']} R={tr['R']} D={tr['D']}", flush=True)
        per_frame.append(frame_ap)

    out = {"frames": FRAMES, "arms": {}}
    for a in ARMS:
        od = f"/home/ubuntu/ckpt/s7verify/{a}"
        os.makedirs(od, exist_ok=True)
        r = eval_utils.eval_final_results(stats[a], od)
        out["arms"][a] = {"AP30": round(float(r[0]) * 100, 3),
                          "AP50": round(float(r[1]) * 100, 3),
                          "AP70": round(float(r[2]) * 100, 3)}
        print(a, out["arms"][a], flush=True)
    out["per_frame"] = per_frame
    with open("/home/ubuntu/ckpt/s7verify/verify_f32.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("WROTE /home/ubuntu/ckpt/s7verify/verify_f32.json", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""S7.2 核验 A：行身份 / 源类型 / 掩码落点（同帧对照）。

对每帧打印：
- 数据集类、ego 字典里 num_veh/num_rsu/num_drone/num_cavs、infra（逐行源类型）
- 前向后的逐行特征均值（0=空行）
- D@k75 掩码下逐行保留的块数
- 注意力掩码逐行可见 token 数（需先 apply_bm_probe_patch.py）
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

TAU = 0.05
BITS = 8
BLK = 24
FRAMES = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["200", "250", "300", "350"])]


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
    V = list(range(1, nv))
    R = list(range(nv, nv + nr))
    D = list(range(nv + nr, nv + nr + nd))
    return {"V": V, "R": R, "D": D}


def main():
    torch.manual_seed(0); np.random.seed(0)
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    print("DS:", ds.__class__.__module__ + "." + ds.__class__.__name__, flush=True)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    out = []
    for idx in FRAMES:
        raw = ds[idx]
        e = raw["ego"]
        rec = {"frame": idx, "ds": ds.__class__.__name__}
        for k in ("num_veh", "num_rsu", "num_drone", "num_cavs"):
            rec[k] = int(e[k]) if k in e else None
        rec["infra"] = list(e["infra"]) if "infra" in e else None
        rec["time_delay"] = [round(float(x), 3) for x in e["time_delay"]] if "time_delay" in e else None
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        ego = batch["ego"]
        rl = int(ego["record_len"][0])
        rec["record_len"] = rl
        rec["collate_keys"] = sorted(ego.keys())

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            model(ego)
        feat = BM.last_feat().detach()
        L, H, W, C = feat.shape[1], feat.shape[2], feat.shape[3], feat.shape[4]
        rec["feat_shape"] = [L, H, W, C]
        rec["row_feat_absmean"] = [round(float(feat[0, r, :, :, :-3].abs().mean()), 4) for r in range(L)]
        nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK
        rec["nblk_per_row"] = nb_h * nb_w

        tr = type_rows(e)
        rec["rows_V"] = tr["V"]; rec["rows_R"] = tr["R"]; rec["rows_D"] = tr["D"]
        rows = [r for r in tr["D"] if r < rl]
        km = np.zeros((L, H, W), dtype=np.float32)
        km[0, :, :] = 1.0
        for r in rows:
            # 与 p_s3r_typing 一致：每行按 |feat| 均值取前 k 块，k=75 即全保留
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
        rec["km_rows_kept"] = [r for r in range(L) if float(km[r].sum()) > 0]
        cnt = []
        for r in range(L):
            c = 0
            for bh in range(nb_h):
                for bw in range(nb_w):
                    if float(km[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)].sum()) > 0:
                        c += 1
            cnt.append(c)
        rec["km_blocks_per_row"] = cnt

        BM.set_quant(tau=TAU, bits=BITS)
        BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
        with torch.no_grad():
            model(ego)
        mt = BM._STATE.get("mask_tensor")
        shp = BM._STATE.get("mask_shape")
        rec["mask_shape"] = list(shp) if shp else None
        if mt is not None:
            t = mt[0]
            axes = [i for i, s in enumerate(t.shape) if s == L]
            if axes:
                ax = axes[0]
                dims = tuple(i for i in range(t.dim()) if i != ax)
                mr = t.sum(dim=dims)
                rec["attn_visible_per_row"] = [int(x) for x in mr.tolist()]
            else:
                rec["attn_visible_per_row"] = None
        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    with open("/home/ubuntu/ckpt/s7verify/probe_routing.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("WROTE /home/ubuntu/ckpt/s7verify/probe_routing.json", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""S7.4 C 段：自车为什么≈0——是点云覆盖不足，还是模型单源定位退化。

对 30 帧：①统计每个 GT 框内有多少自车点；②只开自车行，看召回与中心误差。
判据见 record/2.0.4 第三节。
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
from opencood.utils import common_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

FRAMES = list(range(200, 230))
BLK = 24


def td(d):
    if torch.is_tensor(d):
        return d.to("cuda")
    if isinstance(d, dict):
        return {k: td(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [td(v) for v in d]
    return d


def main():
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    model = train_utils.create_model(cfg).to("cuda").eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()

    rows_out = []
    for idx in FRAMES:
        base, _, _ = ds.retrieve_base_data(idx, cur_ego_pos_flag=False)
        ego_id = [k for k, v in base.items() if v.get("ego")][0]
        pts = None
        for k in ("lidar_np", "origin_lidar"):
            if k in base[ego_id] and base[ego_id][k] is not None:
                pts = np.asarray(base[ego_id][k])[:, :3]
                break
        raw = ds[idx]
        batch = ds.collate_batch_test([raw])
        batch["ego"] = td(batch["ego"])
        ego = batch["ego"]

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            o0 = model(ego)
        r0 = ds.post_process(batch, {"ego": o0})
        gt0 = r0[4] if len(r0) >= 5 else r0[3]
        gb = gt0.cpu().numpy() if gt0 is not None and len(gt0) else np.zeros((0, 7))

        cover = []
        gb = np.asarray(gb)
        if gb.ndim == 3:
            gb = gb.reshape(gb.shape[0], -1, 3)
        for box in gb:
            box = np.asarray(box).reshape(-1, 3)
            c = box.mean(0)
            ext = box.max(0) - box.min(0)
            if pts is None or len(pts) == 0:
                cover.append(0); continue
            m = ((np.abs(pts[:, 0] - c[0]) <= ext[0] / 2.0) &
                 (np.abs(pts[:, 1] - c[1]) <= ext[1] / 2.0) &
                 (np.abs(pts[:, 2] - c[2]) <= ext[2] / 2.0))
            cover.append(int(m.sum()))

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            model(ego)
        feat = BM.last_feat().detach()
        L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
        km = np.zeros((L, H, W), np.float32)
        km[0, :, :] = 1.0
        BM.clear_blocks(); BM.clear_quant(); BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to("cuda"))
        with torch.no_grad():
            o = model(ego)
        BM.clear_blocks(); BM.clear_quant()
        res = ds.post_process(batch, {"ego": o})
        pred = res[0]; gt = res[4] if len(res) >= 5 else res[3]
        pc = pred[:, :3].cpu().numpy() if pred is not None and len(pred) else np.zeros((0, 3))
        gc = gt[:, :3].cpu().numpy() if gt is not None and len(gt) else np.zeros((0, 3))

        gt_poly = list(common_utils.convert_format(gt.cpu().numpy())) if gt is not None and len(gt) else []
        ious = []
        if pred is not None and len(pred) and gt_poly:
            for p in common_utils.convert_format(pred.cpu().numpy()):
                ious.append(float(np.max(common_utils.compute_iou(p, gt_poly))))
        centers = []
        if len(pc) and len(gc):
            d = np.linalg.norm(pc[:, None, :] - gc[None, :, :], axis=2)
            centers = d.min(1).tolist()

        rows_out.append({
            "frame": idx, "n_gt": int(len(gc)), "n_pred": int(len(pc)),
            "cover": cover,
            "frac_gt_ge5": float(np.mean([c >= 5 for c in cover])) if cover else None,
            "median_cover": float(np.median(cover)) if cover else None,
            "recall50": float(np.mean([i >= 0.5 for i in ious])) if ious else 0.0,
            "max_iou": float(np.max(ious)) if ious else 0.0,
            "median_pred_to_gt": float(np.median(centers)) if centers else None,
        })
        print(idx, rows_out[-1], flush=True)

    agg = {
        "n_frames": len(rows_out),
        "frac_gt_with_ge5_ego_pts": float(np.mean([r["frac_gt_ge5"] for r in rows_out if r["frac_gt_ge5"] is not None])),
        "median_cover_all": float(np.median([c for r in rows_out for c in r["cover"]])),
        "mean_recall50": float(np.mean([r["recall50"] for r in rows_out])),
        "median_pred_to_gt": float(np.median([r["median_pred_to_gt"] for r in rows_out if r["median_pred_to_gt"] is not None])),
    }
    with open("/home/ubuntu/ckpt/s74/ego.json", "w", encoding="utf-8") as f:
        json.dump({"frames": rows_out, "agg": agg}, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""S7.4 B 段：test 200–399 全段两臂（D_f32 / VRD_f32）+ 逐帧落盘 + 块 bootstrap。

AP 实现与云端 opencood.utils.eval_utils 完全一致（帧序累加、VOC AP），
bootstrap 只在“选哪些帧”上重采样，不改变 AP 算法。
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

FRAMES = list(range(200, 400))
ARMS = ("D_f32", "VRD_f32")
THS = (0.3, 0.5, 0.7)
BLK = 24


def td(d):
    if torch.is_tensor(d):
        return d.to("cuda")
    if isinstance(d, dict):
        return {k: td(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [td(v) for v in d]
    return d


def voc_ap(rec, prec):
    rec = [0.0] + list(rec) + [1.0]
    prec = [0.0] + list(prec) + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for i in range(1, len(rec)):
        if rec[i] != rec[i - 1]:
            ap += (rec[i] - rec[i - 1]) * prec[i]
    return ap


def ap_of(tps, fps, gts):
    tp = list(tps); fp = list(fps)
    if gts == 0 or not tp:
        return 0.0
    c = 0
    for i, v in enumerate(fp):
        fp[i] += c; c += v
    c = 0
    for i, v in enumerate(tp):
        tp[i] += c; c += v
    rec = [t / gts for t in tp]
    prec = [t / (f + t) for t, f in zip(tp, fp)]
    return voc_ap(rec, prec)


def frame_tp_fp(det_boxes, det_score, gt_boxes, th):
    """与 eval_utils.caluclate_tp_fp 同逻辑，返回本帧 tp/fp 列表。"""
    tp, fp = [], []
    if det_boxes is None or len(det_boxes) == 0:
        return tp, fp
    from opencood.utils import common_utils
    db = common_utils.torch_tensor_to_numpy(det_boxes)
    ds_ = common_utils.torch_tensor_to_numpy(det_score)
    gb = common_utils.torch_tensor_to_numpy(gt_boxes)
    order = np.argsort(-ds_)
    det_poly = list(common_utils.convert_format(db))
    gt_poly = list(common_utils.convert_format(gb))
    for i in range(order.shape[0]):
        p = det_poly[order[i]]
        ious = common_utils.compute_iou(p, gt_poly)
        if len(gt_poly) == 0 or np.max(ious) < th:
            fp.append(1); tp.append(0); continue
        fp.append(0); tp.append(1)
        gt_poly.pop(int(np.argmax(ious)))
    return tp, fp


def main():
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    model = train_utils.create_model(cfg).to("cuda").eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()
    os.makedirs("/home/ubuntu/ckpt/s74", exist_ok=True)

    rec = {a: {th: {"tp": [], "fp": [], "gt": 0} for th in THS} for a in ARMS}
    dump = {a: {"preds": [], "scores": [], "gt": [], "topo": []} for a in ARMS}
    skipped = []

    for n, idx in enumerate(FRAMES):
        raw = ds[idx]
        e = raw["ego"]
        nv, nr, nd = int(e["num_veh"]), int(e["num_rsu"]), int(e["num_drone"])
        batch = ds.collate_batch_test([raw])
        batch["ego"] = td(batch["ego"])
        ego = batch["ego"]
        rl = int(ego["record_len"][0])
        rD = [r for r in range(nv + nr, nv + nr + nd) if r < rl]
        rV = [r for r in range(1, nv) if r < rl]
        rR = [r for r in range(nv, nv + nr) if r < rl]

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            model(ego)
        feat = BM.last_feat().detach()
        L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
        nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK

        for arm in ARMS:
            km = np.zeros((L, H, W), np.float32)
            rows = [0] + rD if arm == "D_f32" else [0] + rV + rR + rD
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
            BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to("cuda"))
            with torch.no_grad():
                o = model(ego)
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            res = ds.post_process(batch, {"ego": o})
            gt = res[4] if len(res) >= 5 else res[3]
            if gt is None or len(gt) == 0:
                skipped.append([idx, arm]); continue
            for th in THS:
                tp, fp = frame_tp_fp(res[0], res[1], gt, th)
                rec[arm][th]["tp"].append(tp)
                rec[arm][th]["fp"].append(fp)
                rec[arm][th]["gt"] += int(len(gt))
            dump[arm]["preds"].append(res[0].cpu().numpy() if res[0] is not None else np.zeros((0, 7)))
            dump[arm]["scores"].append(res[1].cpu().numpy() if res[1] is not None else np.zeros((0,)))
            dump[arm]["gt"].append(gt.cpu().numpy())
            dump[arm]["topo"].append([idx, nv, nr, nd, rl])
        if (n + 1) % 20 == 0:
            print(f"[{n+1}/{len(FRAMES)}] frame {idx} ok", flush=True)

    # 每帧 gt 数单独存，便于子集重算
    gt_per_frame = {a: [] for a in ARMS}
    for a in ARMS:
        gt_per_frame[a] = [int(len(g)) for g in dump[a]["gt"]]

    def ap_sub(arm, th, idxs):
        r = rec[arm][th]
        tps = [t for i in idxs for t in r["tp"][i]]
        fps = [f for i in idxs for f in r["fp"][i]]
        g = int(sum(gt_per_frame[arm][i] for i in idxs))
        return ap_of(tps, fps, g)

    out = {"frames": FRAMES, "skipped": skipped, "arms": {}, "bootstrap": {}}
    idx_all = list(range(len(FRAMES)))
    for a in ARMS:
        out["arms"][a] = {f"AP{int(th*100)}": round(100 * ap_sub(a, th, idx_all), 3) for th in THS}
    d50 = out["arms"]["D_f32"]["AP50"] - out["arms"]["VRD_f32"]["AP50"]
    out["delta_AP50"] = round(d50, 3)

    rng = np.random.default_rng(20261210)
    for bl in (10, 20, 50):
        nb = len(FRAMES) // bl
        blocks = [list(range(i * bl, (i + 1) * bl)) for i in range(nb)]
        deltas = []
        for _ in range(2000):
            pick = rng.integers(0, nb, nb)
            idxs = sorted(i for b in pick for i in blocks[b])
            deltas.append(ap_sub("D_f32", 0.5, idxs) - ap_sub("VRD_f32", 0.5, idxs))
        arr = 100 * np.array(deltas)
        out["bootstrap"][f"block{bl}"] = {
            "mean": round(float(arr.mean()), 3),
            "ci95": [round(float(np.percentile(arr, 2.5)), 3), round(float(np.percentile(arr, 97.5)), 3)],
            "p_gt0": round(float((arr > 0).mean()), 4),
        }
        print(f"block{bl}: mean {arr.mean():.3f} CI {np.percentile(arr,2.5):.3f}..{np.percentile(arr,97.5):.3f}", flush=True)

    np.savez_compressed("/home/ubuntu/ckpt/s74/two_arms_frames.npz",
                        **{f"{a}_preds": np.array(dump[a]["preds"], dtype=object) for a in ARMS},
                        **{f"{a}_scores": np.array(dump[a]["scores"], dtype=object) for a in ARMS},
                        **{f"{a}_gt": np.array(dump[a]["gt"], dtype=object) for a in ARMS},
                        **{f"{a}_topo": np.array(dump[a]["topo"]) for a in ARMS})
    with open("/home/ubuntu/ckpt/s74/two_arms.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

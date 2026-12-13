# -*- coding: utf-8 -*-
"""S8：跨场景 322 帧两臂（D_f32 / VRD_f32）+ 逐帧落盘 + 块 bootstrap（2.0.7 预注册）。

AP 实现与云端 opencood.utils.eval_utils 完全一致（帧序累加、VOC AP），
bootstrap 只在“选哪些帧”上重采样，不改变 AP 算法。
"""
import json
import os
import sys
import pdb

# 该数据集在 CAV 缺时间戳时会 except 里调 pdb.set_trace，必须禁用（2026-12-10 实测）
pdb.set_trace = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('pdb disabled'))

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

FRAMES = list(range(0, 322))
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
    cfg["root_dir"] = "/home/ubuntu/test_hold/test"
    cfg["validate_dir"] = "/home/ubuntu/test_hold/test"
    cfg["test_dir"] = "/home/ubuntu/test_hold/test"
    ds = build_dataset(cfg, visualize=False, train=False)
    model = train_utils.create_model(cfg).to("cuda").eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()
    os.makedirs("/home/ubuntu/ckpt/s8", exist_ok=True)

    rec = {a: {} for a in ARMS}   # arm -> frame_idx -> {"tp":{th:list}, "fp":{th:list}, "gt":int}
    dump = {a: {"preds": [], "scores": [], "gt": [], "topo": []} for a in ARMS}
    skipped = []

    for n, idx in enumerate(FRAMES):
        try:
            raw = ds[idx]
        except Exception as ex:
            skipped.append([idx, 'retrieve:' + type(ex).__name__])
            print(f'skip {idx}: {type(ex).__name__}', flush=True)
            continue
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
            rec[arm][idx] = {"tp": {}, "fp": {}, "gt": int(len(gt))}
            for th in THS:
                tp, fp = frame_tp_fp(res[0], res[1], gt, th)
                rec[arm][idx]["tp"][th] = tp
                rec[arm][idx]["fp"][th] = fp
            dump[arm]["preds"].append(res[0].cpu().numpy() if res[0] is not None else np.zeros((0, 7)))
            dump[arm]["scores"].append(res[1].cpu().numpy() if res[1] is not None else np.zeros((0,)))
            dump[arm]["gt"].append(gt.cpu().numpy())
            dump[arm]["topo"].append([idx, nv, nr, nd, rl])
        if (n + 1) % 20 == 0:
            print(f"[{n+1}/{len(FRAMES)}] frame {idx} ok", flush=True)
        if (n + 1) % 60 == 0:
            fk = sorted(rec[ARMS[0]])
            np.savez_compressed("/home/ubuntu/ckpt/s8/partial.npz",
                                **{f"{a}_tp": np.array([[rec[a][i]["tp"][th] for th in THS] for i in fk], dtype=object) for a in ARMS},
                                **{f"{a}_fp": np.array([[rec[a][i]["fp"][th] for th in THS] for i in fk], dtype=object) for a in ARMS},
                                **{f"{a}_gt": np.array([rec[a][i]["gt"] for i in fk]) for a in ARMS},
                                frames=np.array(fk))

    frames_ok = sorted(rec[ARMS[0]])
    assert all(len(rec[a]) == len(frames_ok) for a in ARMS), "两臂帧集合不一致"

    def ap_sub(arm, th, idxs):
        tps = [t for i in idxs for t in rec[arm][i]["tp"][th]]
        fps = [f for i in idxs for f in rec[arm][i]["fp"][th]]
        g = int(sum(rec[arm][i]["gt"] for i in idxs))
        return ap_of(tps, fps, g)

    out = {"frames": [frames_ok[0], frames_ok[-1], len(frames_ok)], "skipped": skipped, "arms": {}, "bootstrap": {}}
    idx_all = frames_ok
    for a in ARMS:
        out["arms"][a] = {f"AP{int(th*100)}": round(100 * ap_sub(a, th, idx_all), 3) for th in THS}
    d50 = out["arms"]["D_f32"]["AP50"] - out["arms"]["VRD_f32"]["AP50"]
    out["delta_AP50"] = round(d50, 3)

    rng = np.random.default_rng(20261210)
    for bl in (10, 20, 50):
        blocks = [frames_ok[i:i + bl] for i in range(0, len(frames_ok), bl)]
        nb = len(blocks)
        deltas = []
        for _ in range(10000):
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

    np.savez_compressed("/home/ubuntu/ckpt/s8/two_arms_frames.npz",
                        **{f"{a}_preds": np.array(dump[a]["preds"], dtype=object) for a in ARMS},
                        **{f"{a}_scores": np.array(dump[a]["scores"], dtype=object) for a in ARMS},
                        **{f"{a}_gt": np.array(dump[a]["gt"], dtype=object) for a in ARMS},
                        **{f"{a}_topo": np.array(dump[a]["topo"]) for a in ARMS},
                        frames=np.array(frames_ok))
    with open("/home/ubuntu/ckpt/s8/two_arms.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

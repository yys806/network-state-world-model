# -*- coding: utf-8 -*-
"""
AirV2X 同步基线（全传、零等待）+ 类别无关 BEV AP。

按 GPT-2026-11-18 的三条提醒实现：
  1. 不使用它自带的 time_delay（内部 `// 100` 假设 10 Hz，在 5 Hz 上会错一倍）；
     本脚本直接走同步路径（所有源取同一帧）。
  2. ego_type 明确记录为 vehicle（已跑通权重的默认）；UAV-ego 是另一条待验支线。
  3. 记录 Where2comm 内部掩码是否放行全部候选包——把通信阈值打印出来核对。

用法（WSL）：
  python airv2x_sync_baseline.py <model_dir> [--max_frames N]
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import os
import sys
import types

import numpy as np
import torch

# ---------- CPU 垫片（与 run_airv2x_inference_cpu.py 保持一致） ----------
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)

_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD)

_orig_pp = _IFD.post_process


def _pp(self, *a, **k):
    out = _orig_pp(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

    print(f"ego_type = {hypes.get('ego_type')}")
    print(f"active_sensors = {hypes.get('active_sensors')}")
    print(f"collaborators = {hypes.get('collaborators')}")
    print(f"num_class = {hypes.get('num_class')}")
    thr = None
    try:
        thr = hypes["model"]["args"]["fusion_args"]["communication"]["threshold"]
    except Exception:
        pass
    print(f"通信阈值 threshold = {thr}  （越小越放行更多包；需确认同步基线放行全部）")

    ds = build_dataset(hypes, visualize=False, train=False)
    n = len(ds)
    print(f"样本数 {n}")

    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)

    thr_list = [0.3, 0.5, 0.7]
    per_thr = {t: [] for t in thr_list}
    n_gt_total = 0
    frames_done = 0

    for i, batch in enumerate(dl):
        if args.max_frames and i >= args.max_frames:
            break
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        n_gt_total += len(G)
        frames_done += 1
        if pb is None or len(pb) == 0:
            print(f"帧 {i}: 预测 0，GT {len(G)}")
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        dp = list(common_utils.convert_format(P))
        gp = list(common_utils.convert_format(G))
        M = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b in range(len(G)):
                M[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])
        order = np.argsort(-S)
        hit = {}
        for t in thr_list:
            used, recs = set(), []
            for a in order:
                b = int(np.argmax(M[a]))
                if M[a, b] >= t and b not in used:
                    used.add(b)
                    recs.append((float(S[a]), 1))
                else:
                    recs.append((float(S[a]), 0))
            per_thr[t].append(recs)
            hit[t] = sum(x[1] for x in recs)
        print(f"帧 {i}: 预测 {len(P)}, GT {len(G)}, "
              f"IoU>=0.5 命中 {hit[0.5]}, >=0.7 命中 {hit[0.7]}")

    print(f"\n=== 同步基线（全传、零等待）===")
    print(f"帧数 {frames_done}，GT 总数 {n_gt_total}")
    for t in thr_list:
        allrec = [x for r in per_thr[t] for x in r]
        if not allrec:
            print(f"  类别无关 BEV AP@{t}: 无预测")
            continue
        allrec.sort(key=lambda x: -x[0])
        tp = np.cumsum([x[1] for x in allrec])
        fp = np.cumsum([1 - x[1] for x in allrec])
        ap_val = voc_ap(tp / max(n_gt_total, 1), tp / np.maximum(tp + fp, 1e-9))
        print(f"  类别无关 BEV AP@{t}: {ap_val:.4f}   (TP {int(tp[-1])})")


if __name__ == "__main__":
    main()

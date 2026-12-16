# -*- coding: utf-8 -*-
"""
用混淆矩阵定位类别索引关系，并在不同偏移下重算按类 AP。

做法：对每个 GT，取 BEV IoU 最高的预测（IoU>=阈值），记一对 (gt_class, pred_class)。
把候选偏移 s 逐一代入，令 aligned_pred = pred + s，看哪个 s 让按类 AP 最合理。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import types
from collections import Counter, defaultdict

import numpy as np
import torch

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
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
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
    model_dir = sys.argv[1]
    with open(os.path.join(model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(model_dir, model, 16)
    model.eval()
    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)

    conf = Counter()          # (gt_cls, pred_cls) -> n  (IoU>=0.5)
    frames = []               # 每帧: (P, S, plab, G, gcl, M)
    THR = 0.5

    for batch in dl:
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        gcl = list(out[4])
        if pb is None or len(pb) == 0:
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        plab = common_utils.torch_tensor_to_numpy(out[2]).astype(int)
        dp = list(common_utils.convert_format(P))
        gp = list(common_utils.convert_format(G))
        M = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b in range(len(G)):
                M[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])
        frames.append((P, S, plab, G, gcl, M))
        used = set()
        for a in np.argsort(-S):
            b = int(np.argmax(M[a]))
            if M[a, b] >= THR and b not in used:
                used.add(b)
                conf[(int(gcl[b]), int(plab[a]))] += 1

    print("=== 混淆矩阵（行=GT 类别，列=预测类别，IoU>=0.5）===")
    gtcs = sorted({k[0] for k in conf})
    pcs = sorted({k[1] for k in conf})
    print("GT\\Pred " + " ".join(f"{p:>5}" for p in pcs))
    for g in gtcs:
        row = " ".join(f"{conf.get((g, p), 0):>5}" for p in pcs)
        print(f"{g:>7} " + row)

    print("\n=== 各偏移下的按类 AP@0.5 ===")
    n_gt_per_cls = Counter()
    for (P, S, plab, G, gcl, M) in frames:
        for c in gcl:
            n_gt_per_cls[int(c)] += 1

    for shift in [-1, 0, 1, 2]:
        per_cls = {}
        for c in sorted(n_gt_per_cls):
            recs = []
            for (P, S, plab, G, gcl, M) in frames:
                order = np.argsort(-S)
                used = set()
                for a in order:
                    aligned = int(plab[a]) + shift
                    is_gt_c = [b for b in range(len(G)) if int(gcl[b]) == c]
                    if not is_gt_c:
                        continue
                    best = max(is_gt_c, key=lambda b: M[a, b])
                    if aligned == c and M[a, best] >= THR and best not in used:
                        used.add(best)
                        recs.append((float(S[a]), 1))
                    elif aligned == c:
                        recs.append((float(S[a]), 0))
            if not recs:
                per_cls[c] = 0.0
                continue
            recs.sort(key=lambda x: -x[0])
            tp = np.cumsum([x[1] for x in recs])
            fp = np.cumsum([1 - x[1] for x in recs])
            ap = voc_ap(tp / n_gt_per_cls[c], tp / np.maximum(tp + fp, 1e-9))
            per_cls[c] = ap
        mean = float(np.mean(list(per_cls.values()))) if per_cls else 0.0
        detail = " ".join(f"C{c}={v:.3f}" for c, v in per_cls.items())
        print(f"  shift={shift:+d}: mAP@0.5={mean:.4f}   {detail}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
在 mini/test 场景（已验证正常）上跑同步基线，并同时给出：
  - 全传（同步、零等待）的类别无关 BEV AP@0.3/0.5/0.7
  - 逐帧的预测数 / GT 数 / 命中数，便于判断场景是否正常

用法（WSL）：
  python airv2x_baseline_minitest.py <model_dir>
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

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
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
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

    ds = build_dataset(hypes, visualize=False, train=False)
    print(f"样本数 {len(ds)}")

    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)

    thrs = [0.3, 0.5, 0.7]
    rec_by_thr = {t: [] for t in thrs}
    n_gt = 0
    n_frame = 0

    for i, batch in enumerate(dl):
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        n_gt += len(G)
        n_frame += 1
        if pb is None or len(pb) == 0:
            print(f"帧 {i}: 预测 0 / GT {len(G)}")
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
        line = f"帧 {i}: 预测 {len(P)} / GT {len(G)}"
        for t in thrs:
            used, recs = set(), []
            for a in order:
                b = int(np.argmax(M[a]))
                if M[a, b] >= t and b not in used:
                    used.add(b)
                    recs.append((float(S[a]), 1))
                else:
                    recs.append((float(S[a]), 0))
            rec_by_thr[t].extend(recs)
            line += f" | IoU>={t} 命中 {sum(x[1] for x in recs)}"
        print(line)

    print(f"\n=== mini/test 同步基线（全传、零等待）===")
    print(f"帧数 {n_frame}，GT 总数 {n_gt}")
    for t in thrs:
        r = sorted(rec_by_thr[t], key=lambda x: -x[0])
        if not r:
            print(f"  AP@{t}: 无预测")
            continue
        tp = np.cumsum([x[1] for x in r])
        fp = np.cumsum([1 - x[1] for x in r])
        val = voc_ap(tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1e-9))
        print(f"  AP@{t}: {val:.4f}  (TP {int(tp[-1])})")


if __name__ == "__main__":
    main()

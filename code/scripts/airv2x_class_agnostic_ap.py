# -*- coding: utf-8 -*-
"""
类别无关 AP：忽略类别索引，只按 BEV IoU 匹配，算出 AirV2X 官方权重在该数据上的真实检出水平。

背景：官方 eval 按类别比 AP，但发布的 mini 里 objects.pkl 的 class id（多为 3）
与 checkpoint 训练时的类别索引不一致，导致 AP 恒为 0。这里把类别统一，验证检测本身。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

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

# ---- 垫片：我们只解了点云/元数据/标注（省下载量），没有相机与地图文件。
#      parse_timestamp_agent 用 setdefault 建键，没有文件就没有键，加载器会 KeyError。
#      这里补空列表；load_camera_data([]) 本身就返回 []，安全。
from opencood.utils import airv2x_utils as _au  # noqa: E402
_orig_pta = _au.parse_timestamp_agent


def _pta(path):
    d = _orig_pta(path)
    for k in ("cameras", "depth", "map"):
        d.setdefault(k, [])
    return d


_au.parse_timestamp_agent = _pta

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

# ---- 垫片：只解了点云/标注，没有 10 张分割 BEV 图；我们不做分割任务，
#      给一个全零图占位，避免断言失败。
_orig_wsm = _IFD._wrap_segmentation_map


def _wsm(self, imgs, mode):
    if not imgs:
        return np.zeros((512, 512), dtype=np.uint8)
    return _orig_wsm(self, imgs, mode)


_IFD._wrap_segmentation_map = _wsm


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

    records = []          # (score, is_tp) per threshold
    n_gt_total = 0
    thr_list = [0.3, 0.5, 0.7]

    for i, batch in enumerate(dl):
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        n_gt_total += len(G)
        if pb is None or len(pb) == 0:
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        dpoly = list(common_utils.convert_format(P))
        gpoly = list(common_utils.convert_format(G))
        # 每个预测对每个 GT 的 BEV IoU
        M = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b in range(len(G)):
                M[a, b] = float(common_utils.compute_iou(dpoly[a], [gpoly[b]])[0])
        order = np.argsort(-S)
        rec = {t: [] for t in thr_list}
        for t in thr_list:
            used = set()
            for a in order:
                b = int(np.argmax(M[a]))
                if M[a, b] >= t and b not in used:
                    used.add(b)
                    rec[t].append((float(S[a]), 1))
                else:
                    rec[t].append((float(S[a]), 0))
        records.append(rec)
        print(f"帧 {i}: 预测 {len(P)}，GT {len(G)}，"
              f"IoU>=0.5 命中 {sum(1 for x in rec[0.5] if x[1]==1)}")

    print(f"\n总 GT {n_gt_total}")
    for t in thr_list:
        allrec = []
        for r in records:
            allrec.extend(r[t])
        allrec.sort(key=lambda x: -x[0])
        tp = np.cumsum([x[1] for x in allrec])
        fp = np.cumsum([1 - x[1] for x in allrec])
        rec_c = tp / max(n_gt_total, 1)
        prec_c = tp / np.maximum(tp + fp, 1e-9)
        ap = voc_ap(rec_c, prec_c)
        print(f"  类别无关 BEV AP@{t}: {ap:.4f}   (TP {int(tp[-1]) if len(tp) else 0})")


if __name__ == "__main__":
    main()

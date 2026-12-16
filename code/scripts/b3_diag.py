# -*- coding: utf-8 -*-
"""0.6.4 B3 分层诊断：回答三家会审提出的三个问题。

Q1 为什么「仅 ego」在不同批次差 43%（0.2015 / 0.1143 / 0.0150）？
Q2 47 帧里 31 帧只有 5 源，前后段混合是否把数字拉低？——分层报
Q3 全传端点是否缺同口径对照？——补「原生 / 全量INT8 / 仅ego」三点

做法：取 12 帧（前段高源数 6 帧 + 后段 5 源 6 帧），三种模式各跑一遍，
逐帧记录 TP/FP/GT，既能算每帧 AP，也能按段汇总。

三种模式：
  native   ：不改特征（官方原生推理，参照）
  int8_all ：全部源逐块 INT8 量化→解量化（B2 口径）
  ego_only ：远端源置零、ego 保留（= B3 的 p=0，注意 ego 是 src_idx 0）

输出 b3_diag.json
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import json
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
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

from b3_core import BLK, qdq_block  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
install()

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.path.join(ART, "b3_diag.json")
CUR = {"mode": "native"}

_fuse = W.Where2comm.forward


def _quant_all(x):
    X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    N, C, H, Wd = X.shape
    out = np.zeros_like(X)
    for s in range(N):
        for r0 in range(0, H, BLK):
            for c0 in range(0, Wd, BLK):
                hh, ww = min(BLK, H - r0), min(BLK, Wd - c0)
                q, _ = qdq_block(X[s, :, r0:r0 + hh, c0:c0 + ww])
                out[s, :, r0:r0 + hh, c0:c0 + ww] = q
    return torch.from_numpy(out) if hasattr(x, "detach") else out


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    m = CUR["mode"]
    if m == "int8_all":
        x = _quant_all(x)
    elif m == "ego_only":
        x2 = x.clone()
        if x.shape[0] > 1:
            x2[1:] = 0.0          # ego 是 0 号，只清远端
        x = x2
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")


def n_src_of(batch):
    tot = 0
    for t in agent_order:
        rl = batch["ego"].get(t, {}).get("record_len", None)
        if rl is not None:
            tot += int(np.asarray(rl.detach().cpu().numpy()).ravel()[0])
    return tot


dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

batches = []
for i, b in enumerate(dl):
    batches.append((i, b, n_src_of(b)))

print(f"数据集共 {len(batches)} 帧")
from collections import Counter
print("源数分布:", dict(sorted(Counter(n for _, _, n in batches).items())))

high = [(i, b) for i, b, n in batches if n >= 8][:6]
low = [(i, b) for i, b, n in batches if n <= 5][:6]
picked = high + low
print(f"选取：高源数 {[i for i,_ in high]}｜低源数 {[i for i,_ in low]}\n")

results = {}
for mode in ("native", "int8_all", "ego_only"):
    CUR["mode"] = mode
    per = []
    agg = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    for idx, batch in picked:
        st = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, pl, gb, gcl, _ = out
        n_gt = 0 if gb is None else len(gb)
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    st[t]["gt"] += len(gb)
                    agg[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, st, t)
                    EV.caluclate_tp_fp(pb, ps, gb, agg, t)
        aps = {}
        for t in THRS:
            ap, _, _ = EV.calculate_ap(st, t, False)
            aps[f"ap@{t:.1f}"] = round(float(ap), 6)
        per.append({"idx": idx, "n_src": n_src_of(batch), "n_gt": n_gt,
                    "n_pred": 0 if pb is None else len(pb), **aps})
    aggs = {}
    for t in THRS:
        ap, _, _ = EV.calculate_ap(agg, t, False)
        aggs[f"ap@{t:.1f}"] = round(float(ap), 6)
    results[mode] = {"aggregate": aggs, "per_frame": per}
    print(f"{mode:>9}: 汇总 AP@0.5={aggs['ap@0.5']:.4f}  AP@0.3={aggs['ap@0.3']:.4f}  AP@0.7={aggs['ap@0.7']:.4f}")
    for r in per:
        print(f"    帧{r['idx']:>2} N={r['n_src']:>2} GT={r['n_gt']:>3} pred={r['n_pred']:>3} "
              f"AP@0.5={r['ap@0.5']:.4f}")

# 分段汇总
print("\n=== 分层（仅 ego 模式，看前后段差异）===")
for seg_name, seg_idx in (("高源数", [i for i, _ in high]), ("低源数", [i for i, _ in low])):
    st = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
    CUR["mode"] = "ego_only"
    for idx, batch in picked:
        if idx not in seg_idx:
            continue
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, pl, gb, gcl, _ = out
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    st[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, st, t)
    a = {}
    for t in THRS:
        ap, _, _ = EV.calculate_ap(st, t, False)
        a[f"ap@{t:.1f}"] = round(float(ap), 6)
    results.setdefault("ego_only_segments", {})[seg_name] = a
    print(f"  {seg_name}: AP@0.3={a['ap@0.3']:.4f}  AP@0.5={a['ap@0.5']:.4f}  AP@0.7={a['ap@0.7']:.4f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

# -*- coding: utf-8 -*-
"""0.9.5 前置：统计「部分到达」有多常见。

只读账本、不做推理。目的：判断源级掩码 vs token 级掩码的差别有没有可能
显现——如果每帧每源要么几乎全到、要么几乎全不到，两者必然接近，实验无意义。

输出 artifacts/partial_arrival_stats.json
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
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402

from b3_core import build_ledger  # noqa: E402
from b3_determinism_patch import install  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)

install()

# post_process 返回 7 项，inference_utils 按 6 项解包 —— 与 b3_sweep_v3 同一补丁
_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "12"))
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
TIERS = [0.25, 0.50]
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "partial_arrival_stats.json")

CUR = {"capture": False, "x": None}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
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

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)


def meta_from_batch(batch, N):
    counts = {}
    for t in agent_order:
        rl = batch["ego"].get(t, {}).get("record_len", None)
        counts[t] = int(np.asarray(rl.detach().cpu().numpy()).ravel()[0]) if rl is not None else 0
    meta, s = [], 0
    for t in agent_order:
        for k in range(counts.get(t, 0)):
            if s >= N:
                break
            meta.append({"src_idx": s, "src_type": t,
                         "is_ego": (t == ego_type and k == 0), "agent_id": f"{t}_{k}"})
            s += 1
    while len(meta) < N:
        meta.append({"src_idx": len(meta), "src_type": "unknown", "is_ego": False,
                     "agent_id": f"u{len(meta)}"})
    return meta[:N]


def attach_l2(rows, X):
    for r in rows:
        s, r0, c0 = r["src_idx"], r["blk_r0"], r["blk_c0"]
        hh, ww = r["blk_hh"], r["blk_ww"]
        r["l2"] = float(np.linalg.norm(X[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float64)))


def pick(rows, budget, key):
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    if key == "l2":
        cand.sort(key=lambda r: (-r["l2"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    else:
        cand.sort(key=lambda r: (r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    used = 0
    for r in cand:
        if used + r["billed_bytes"] <= budget:
            r["sent"] = 1
            r["arrived"] = 1
            used += r["billed_bytes"]
    return used


res = {"n_frames": NFRAMES, "tiers": {f"{t:.2f}": {} for t in TIERS}}

for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    CUR["capture"] = True
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    CUR["capture"] = False
    x = CUR["x"]
    N = x.shape[0]
    meta = meta_from_batch(batch, N)
    base_rows, full_bytes, n_nonempty = build_ledger(x, meta, f"val|{i:03d}", seed=SEL_SEED)
    attach_l2(base_rows, x)
    print(f"帧 {i} N={N} 非空={n_nonempty} full={full_bytes:,}B")

    for tier in TIERS:
        budget = int(np.floor(tier * full_bytes))
        for name in ("l2", "rand"):
            rows = [dict(r) for r in base_rows]
            pick(rows, budget, name)
            by = {}
            for r in rows:
                e = by.setdefault(r["src_idx"], {"total": 0, "sent": 0, "ego": r["is_ego"]})
                if r["is_empty"] == 0:
                    e["total"] += 1
                    if r["sent"] == 1:
                        e["sent"] += 1
            d = res["tiers"][f"{tier:.2f}"].setdefault(
                name, {"n_src": 0, "all": 0, "none": 0, "partial": 0,
                       "ratios": [], "frames": 0})
            d["frames"] += 1
            for s, e in by.items():
                if e["ego"] or e["total"] == 0:
                    continue
                ratio = e["sent"] / e["total"]
                d["n_src"] += 1
                d["ratios"].append(ratio)
                if ratio >= 0.999:
                    d["all"] += 1
                elif ratio <= 0.001:
                    d["none"] += 1
                else:
                    d["partial"] += 1

summary = {}
for tk, tv in res["tiers"].items():
    for sk, sv in tv.items():
        rs = sv.pop("ratios", [])
        summary[f"{tk}_{sk}"] = {
            "n_src_total": sv["n_src"],
            "全到": sv["all"], "完全没到": sv["none"], "部分到达": sv["partial"],
            "部分占比": round(sv["partial"] / max(sv["n_src"], 1), 4),
            "到达比例中位": round(float(np.median(rs)), 4) if rs else None,
            "到达比例均值": round(float(np.mean(rs)), 4) if rs else None,
            "落在0.1到0.9之间": int(sum(1 for q in rs if 0.1 < q < 0.9)),
        }
res["summary"] = summary

with open(OUT, "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}\n")
print(f"{'配置':<14}{'源数':>6}{'全到':>7}{'没到':>7}{'部分':>7}{'部分占比':>10}{'中位':>8}")
print("-" * 64)
for k, v in summary.items():
    print(f"{k:<14}{v['n_src_total']:>6}{v['全到']:>7}{v['完全没到']:>7}"
          f"{v['部分到达']:>7}{v['部分占比']:>10.2%}{v['到达比例中位']:>8.3f}")

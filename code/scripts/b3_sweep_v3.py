# -*- coding: utf-8 -*-
"""0.6.0 B3 重跑（48 帧）：确定性补丁 + 元数据计费 + 正确 ego 处理。

与旧版（b3_sweep_v2）的差异：
  1. 启用 b3_determinism_patch（__getitem__ 定种子）→ 跨脚本可复现
  2. 计费含元数据 3 B/块（置信度摘要，按研究者设计）
  3. ego 由账本 is_ego 标记识别（不靠下标猜）

档位：0（仅 ego 参照）、0.10、0.25、0.50、0.75、1.00
主指标：类别无关 BEV AP，官方 caluclate_tp_fp + calculate_ap(global_sort=False)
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

from b3_core import build_ledger, reconstruct, select_blocks  # noqa: E402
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

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "48"))
TIERS = ([float(x) for x in os.environ["TIERS_CSV"].split(",")]
         if os.environ.get("TIERS_CSV") else [0.00, 0.10, 0.25, 0.50, 0.75, 1.00])
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.environ.get("OUT_PATH") or (
    os.path.join(ART, "b3_sweep_48f.json") if NFRAMES >= 40
    else os.path.join(ART, "b3_sweep_v3.json"))

CUR = {"rows": None, "capture": False, "x": None}

_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    if CUR["rows"] is None:
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    xr = reconstruct(x, CUR["rows"], sent_only=True)
    return _fuse(self, xr, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
print(f"ego_type={ego_type} agent_order={agent_order} NFRAMES={NFRAMES}\n")

STAT = {f"{p:.2f}": {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS} for p in TIERS}
TOT = {f"{p:.2f}": {"budget": 0, "used": 0, "sent": 0, "cand": 0, "frames": 0} for p in TIERS}
FRAME_LOG = []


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


dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

done = 0
for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    frame_id = f"val|{i:03d}"

    CUR["capture"] = True
    CUR["rows"] = None
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    CUR["capture"] = False
    x = CUR["x"]
    N = x.shape[0]

    meta = meta_from_batch(batch, N)
    base_rows, full_bytes, n_nonempty = build_ledger(x, meta, frame_id, seed=SEL_SEED)

    for p in TIERS:
        key = f"{p:.2f}"
        rows = [dict(r) for r in base_rows]
        budget = 0 if p == 0 else int(np.floor(p * full_bytes))
        if p == 0:
            for r in rows:
                r["sent"] = 0
                r["arrived"] = 0
            used = 0
        else:
            used = select_blocks(rows, budget)

        CUR["rows"] = rows
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        CUR["rows"] = None

        pb, ps, pl, gb, gcl, _ = out
        st = STAT[key]
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    st[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, st, t)

        TOT[key]["budget"] += budget
        TOT[key]["used"] += used
        TOT[key]["sent"] += sum(r["sent"] for r in rows)
        TOT[key]["cand"] += sum(1 for r in rows if not r["is_empty"] and not r["is_ego"])
        TOT[key]["frames"] += 1

    FRAME_LOG.append({"frame": frame_id, "N_src": int(N), "full_bytes": int(full_bytes),
                      "n_nonempty": int(n_nonempty)})
    done += 1
    print(f"帧{i}: N={N} 非空{n_nonempty} full={full_bytes:,}B  [{done}/{min(NFRAMES, 48)}]", flush=True)

results = {}
print("\n=== 结果 ===", flush=True)
print(f"{'档位':>6} {'AP@0.3':>8} {'AP@0.5':>8} {'AP@0.7':>8} {'发送块':>8} {'发送比':>8} {'利用率':>8}", flush=True)
print("-" * 70, flush=True)
for p in TIERS:
    key = f"{p:.2f}"
    aps = {}
    for t in THRS:
        ap, _, _ = EV.calculate_ap(STAT[key], t, False)
        aps[f"ap@{t:.1f}"] = round(float(ap), 6)
    tot = TOT[key]
    util = round(tot["used"] / tot["budget"], 4) if tot["budget"] > 0 else None
    sr = round(tot["sent"] / tot["cand"], 4) if tot["cand"] else None
    results[key] = {"p": p, **aps, "budget_total": int(tot["budget"]),
                    "used_total": int(tot["used"]), "utilization": util,
                    "sent_blocks": int(tot["sent"]), "cand_blocks": int(tot["cand"]),
                    "sent_ratio": sr, "frames": tot["frames"]}
    print(f"{p:>6.2f} {aps['ap@0.3']:>8.4f} {aps['ap@0.5']:>8.4f} {aps['ap@0.7']:>8.4f} "
          f"{tot['sent']:>8} {(sr or 0):>8.3f} {(util or 0):>8.4f}", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"tiers": results, "frames": FRAME_LOG, "model_dir": MODEL,
               "n_frames": NFRAMES,
               "metric": "类别无关 BEV AP；官方 caluclate_tp_fp + calculate_ap(global_sort=False)",
               "billing": "payload + 5B 头 + 3B 元数据/块",
               "note": "带 b3_determinism_patch"}, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}", flush=True)

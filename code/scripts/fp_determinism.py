# -*- coding: utf-8 -*-
"""0.5.5 浮点确定性测试：同一帧、同一进程内连续两次前向，特征是否逐位相同。

背景：b3_ledger.py 与 b3_sweep_v2.py 对同一帧给出 648,542 B 与 648,517 B（差 25 B），
但同 N_src、同非空块数。已排除随机种子（0.5.2 旧版测试未复现差异）。

候选根因：CPU 卷积在多线程下的浮点累加顺序不固定。

做法（跑前写死）：
  F1 同进程内对同一 batch 连续前向 3 次，比较三次 x 的字节哈希
  F2 在 OMP_NUM_THREADS=1 / torch.set_num_threads(1) 下重复 F1
判据：
  若 F1 三次哈希不同而 F2 相同 → 根因是线程级浮点非确定性，须固定线程数
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import hashlib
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

SINGLE = os.environ.get("SINGLE_THREAD", "0") == "1"
if SINGLE:
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"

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

from b3_core import build_ledger  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
SEED_BASE = 20261121
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.path.join(ART, f"fp_determinism_{'single' if SINGLE else 'multi'}.json")

CAP = {}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    CAP["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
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
batch = None
for i, b in enumerate(dl):
    batch = b
    break

print(f"线程数: torch={torch.get_num_threads()}  SINGLE={SINGLE}\n")
res = {"single_thread": SINGLE, "torch_threads": int(torch.get_num_threads()), "runs": []}

for r in range(3):
    np.random.seed(SEED_BASE)
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    x = CAP["x"]
    h = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    meta = meta_from_batch(batch, x.shape[0])
    rows, full, nne = build_ledger(x, meta, "fp|0")
    res["runs"].append({"run": r, "x_hash": h[:16], "full": full, "n_nonempty": nne})
    print(f"  第 {r} 次: x_hash={h[:16]}  full={full:,}  非空{nne}")

hashes = {r["x_hash"] for r in res["runs"]}
fulls = {r["full"] for r in res["runs"]}
res["x_identical"] = len(hashes) == 1
res["full_identical"] = len(fulls) == 1
print(f"\n三次 x 哈希一致：{res['x_identical']}")
print(f"三次 full_bytes 一致：{res['full_identical']}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"已写 {OUT}")

# -*- coding: utf-8 -*-
"""0.6.4 跨进程确定性测试：同一帧在两个独立进程中是否给相同特征。

背景：
  - 0.5.9 的验证只证明「同一进程内，1 次与 7 次推理结果相同」；
  - 但 b3_ledger.py 与 b3_sweep_v2.py 曾对同一帧给出 648,542 / 648,517（跨进程不同）；
  - Claude 怀疑 async 时延，**已核实配置无 wild_setting 段 → async_flag=False，时延关闭**，故不是它。

真正候选：
  1. PYTHONHASHSEED 随机化 → set/dict 遍历顺序变 → 源顺序变
  2. 线程级浮点非确定性（同进程内已排除）
  3. 别的无种子随机源

本脚本只做一件事：打印单帧的 x 哈希与 full_bytes，供两次独立进程对比。
跑两次，比较输出。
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

TH = int(os.environ.get("THREADS", "0"))
if TH > 0:
    torch.set_num_threads(TH)
    print(f"[threads] torch.set_num_threads({TH})")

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

USE_PATCH = os.environ.get("PATCH", "0") == "1"

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

if USE_PATCH:
    from b3_determinism_patch import install
    install()

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
CAP = {}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if "x" not in CAP:
        CAP["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)
for i, batch in enumerate(dl):
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    break

x = CAP["x"]
h = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

from b3_core import build_ledger  # noqa: E402


def meta_from_batch(batch, N):
    agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
    ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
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


meta = meta_from_batch(batch, x.shape[0])
rows, full, nne = build_ledger(x, meta, "det|0")

print(f"PATCH={USE_PATCH}  PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '随机')}")
print(f"N_src={x.shape[0]}")
print(f"x_sha256={h[:32]}")
print(f"full_bytes={full}")
print(f"n_nonempty={nne}")
print(f"x_sum={float(x.sum()):.6f}")

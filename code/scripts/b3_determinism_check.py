# -*- coding: utf-8 -*-
"""0.5.2 可复现性修复验证：同一帧「1 次推理」与「7 次推理」必须给出相同特征。

问题（0.5.1）：basedataset.py 第 748 行 `np.random.uniform` 无种子，
导致每帧抽到的 async 噪声取决于此前抽了多少次。
所以 b3_ledger.py（每帧 1 次）与 b3_sweep_v2.py（每帧 7 次）特征不同。

修复：每次推理前 `np.random.seed(BASE + frame_index)`。

验证（跑前写死）：
  V1 修复后，模式 A（1 次/帧）与模式 B（7 次/帧）的 full_bytes 必须逐字节相同
  V2 不修复时，两者应当不同（作为对照，证明这个测法能发现问题）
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

batches = []
for i, batch in enumerate(dl):
    if i >= 2:
        break
    batches.append(batch)
print(f"取到 {len(batches)} 帧用于验证\n")

results = {}

for do_seed in (False, True):
    tag = "seed" if do_seed else "noseed"
    per_frame = []
    for idx, batch in enumerate(batches):
        CAP.clear()
        n_calls = 1 if idx == 0 else 7      # 帧0 调 1 次，帧1 调 7 次
        for c in range(n_calls):
            if do_seed:
                np.random.seed(SEED_BASE + idx)
            with torch.no_grad():
                inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        x = CAP["x"]
        meta = meta_from_batch(batch, x.shape[0])
        rows, full, nne = build_ledger(x, meta, f"v|{idx}")
        per_frame.append({"idx": idx, "n_calls": n_calls, "full": full,
                          "n_nonempty": nne, "x_hash": float(x.sum())})
        print(f"  [{tag}] 帧{idx} 调用{n_calls}次 full={full:,} 非空{nne}")
    results[tag] = per_frame

# 判据：同一帧在不同调用次数下 full_bytes 是否相同（各自内部比较）
print("\n=== 判定 ===")
for tag in ("noseed", "seed"):
    fr = results[tag]
    # 帧0 用 1 次、帧1 用 7 次；真正要比的是「同帧不同调用次数」
    # 这里改比：seed 模式下重跑帧0（7 次），看是否与 1 次相同

# 更直接的验证：seed 模式下，帧0 分别跑 1 次和 7 次
def run_frame(batch, idx, n_calls, do_seed):
    CAP.clear()
    for c in range(n_calls):
        if do_seed:
            np.random.seed(SEED_BASE + idx)
        with torch.no_grad():
            inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    x = CAP["x"]
    meta = meta_from_batch(batch, x.shape[0])
    rows, full, nne = build_ledger(x, meta, f"v|{idx}")
    return full, nne, float(x.sum())


print("帧0 在不同调用次数下的 full_bytes：")
for do_seed in (False, True):
    a = run_frame(batches[0], 0, 1, do_seed)
    b = run_frame(batches[0], 0, 7, do_seed)
    tag = "修复后(seed)" if do_seed else "未修复(noseed)"
    print(f"  {tag}: 1次={a[0]:,}  7次={b[0]:,}  相同={a[0]==b[0]}")
    results[f"frame0_{'seed' if do_seed else 'noseed'}"] = {
        "one_call": a[0], "seven_calls": b[0], "identical": a[0] == b[0]}

ok = results["frame0_seed"]["identical"]
print(f"\nV1 修复后一致：{'通过' if ok else '失败'}")
print(f"V2 未修复时应不一致：{'符合预期' if not results['frame0_noseed']['identical'] else '未复现差异'}")

import json
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b3_determinism_check.json")
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

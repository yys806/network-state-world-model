# -*- coding: utf-8 -*-
"""0.5.3 确定性正确测试：按 __getitem__ 设种子 vs 不设。

之前 0.5.2 的测试设计有缺陷：只在第一次 forward 抓特征，
所以「1 次调用」和「7 次调用」抓到的都是第一次的结果，自然相同。

真正的差异来自：__getitem__ 每次取帧都会消耗 RNG（time_delay 的 uniform），
所以「两次取帧之间插入了几次 forward」会改变下一帧看到的 RNG 状态。

正确测法：
  模式 P1：每帧取一次数据 + 1 次推理
  模式 P2：每帧取一次数据 + 7 次推理
  比较两模式下的帧 0 与帧 1 的 full_bytes 是否相同。

修复：patch __getitem__，入口处 np.random.seed(BASE + idx)。

判据（跑前写死）：
  R1 不修复时，P1 与 P2 的 full_bytes 应不同（证明测法能发现问题）
  R2 修复后，P1 与 P2 的 full_bytes 必须逐字节相同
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
OUT = os.path.join(ART, "b3_determinism2.json")

USE_DET_GETITEM = os.environ.get("DET", "1") == "1"

_orig_getitem = _IFD.__getitem__


def _det_getitem(self, idx):
    np.random.seed(SEED_BASE + int(idx))
    return _orig_getitem(self, idx)


if USE_DET_GETITEM:
    _IFD.__getitem__ = _det_getitem
    print("已启用 __getitem__ 定种子")
else:
    print("未启用 __getitem__ 定种子")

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


def run_pattern(n_calls, n_frames=3):
    """每个 DataLoader 迭代取一帧，然后连跑 n_calls 次推理。返回各帧 full_bytes。"""
    np.random.seed(12345)          # 固定起点，模拟「脚本刚启动」
    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    out = []
    for i, batch in enumerate(dl):
        if i >= n_frames:
            break
        CAP.clear()
        for c in range(n_calls):
            np.random.seed(SEED_BASE + i) if USE_DET_GETITEM else None
            with torch.no_grad():
                inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        x = CAP["x"]
        meta = meta_from_batch(batch, x.shape[0])
        rows, full, nne = build_ledger(x, meta, f"p|{i}")
        out.append({"frame": i, "n_calls": n_calls, "full": full, "n_nonempty": nne})
        print(f"    calls={n_calls} 帧{i}: full={full:,} 非空{nne}")
    return out


print("\n模式 P1（每帧 1 次推理）：")
p1 = run_pattern(1)
print("模式 P2（每帧 7 次推理）：")
p2 = run_pattern(7)

same = all(a["full"] == b["full"] for a, b in zip(p1, p2))
print(f"\n两模式各帧 full_bytes 是否相同：{same}")
for a, b in zip(p1, p2):
    print(f"  帧{a['frame']}: P1={a['full']:,}  P2={b['full']:,}  差={b['full']-a['full']:+,}")

res = {"det_getitem": USE_DET_GETITEM, "p1": p1, "p2": p2, "identical": same}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print("R2 修复后一致：" + ("通过" if (USE_DET_GETITEM and same) else ("失败" if USE_DET_GETITEM else "未启用")))

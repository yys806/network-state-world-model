# -*- coding: utf-8 -*-
"""PIJWM 计时探针：实测「装配打包」与「检测前向」各要多久。

用途：回答「20 ms 打包 / 40 ms 检测」是算过的还是拍的。
只跑 1 帧，不做实验，不写产物（除本脚本打印）。

指标：
  T_fwd      整帧检测（骨干 + 沿路融合 + 检测头 + 后处理）
  T_pack     把所有非空块打包一遍（逐块 INT8 量化 + zlib level 6 + 5 B 头）
  T_quant    上面拆出来：纯量化
  T_zlib     上面拆出来：纯压缩
  T_zlib1    同上但 zlib level 1（对比快速档）
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import time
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
import zlib  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402

from b3_core import block_grid  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

install()

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")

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
dl = DataLoader(ds, batch_size=1, num_workers=0, shuffle=False,
                collate_fn=ds.collate_batch_test, drop_last=False)

batch = next(iter(dl))

# 预热一次（不计时），顺带拿到 x
CUR["capture"] = True
with torch.no_grad():
    inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
CUR["capture"] = False
x = CUR["x"]
N, C, H, Wd = x.shape
print(f"特征图: N={N} C={C} H={H} W={Wd} dtype={x.dtype}", flush=True)
np.save("/tmp/pijwm_x_cache.npy", x.astype(np.float32))

# 正式计时：检测前向
REP_FWD = int(os.environ.get("REP_FWD", "2"))
tf = []
for _ in range(REP_FWD):
    t0 = time.perf_counter()
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    tf.append((time.perf_counter() - t0) * 1000)
print(f"T_fwd = {min(tf):.0f} ms（{REP_FWD} 次取最小: "
      f"{', '.join(f'{v:.0f}' for v in tf)}）", flush=True)

# 打包计时
blocks = block_grid(H, Wd)
print(f"块网格: {len(blocks)} 块/源 × {N} 源", flush=True)

t_q = t_z = t_z1 = 0.0
n_nonempty = 0
tot_payload = 0
tot_pay1 = 0
per_block = []

for s in range(N):
    for (r0, c0, hh, ww) in blocks:
        p = np.ascontiguousarray(x[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float32))
        t0 = time.perf_counter()
        amax = float(np.abs(p).max())
        if amax <= 0:
            t_q += (time.perf_counter() - t0) * 1000
            continue
        scale = amax / 127.0
        q = np.clip(np.round(p / scale), -127, 127).astype(np.int8)
        t1 = time.perf_counter()
        n6 = len(zlib.compress(q.tobytes(), 6))
        t2 = time.perf_counter()
        n1 = len(zlib.compress(q.tobytes(), 1))
        t3 = time.perf_counter()
        t_q += (t1 - t0) * 1000
        t_z += (t2 - t1) * 1000
        t_z1 += (t3 - t2) * 1000
        n_nonempty += 1
        tot_payload += n6 + 5
        tot_pay1 += n1 + 5
        per_block.append(((t1 - t0) * 1000, (t2 - t1) * 1000, n6))

pb = np.array(per_block) if per_block else np.zeros((0, 3))
print(f"非空块: {n_nonempty}（{N} 源 × {len(blocks)} 块里）", flush=True)
print(f"T_quant = {t_q:.0f} ms    T_zlib6 = {t_z:.0f} ms    T_zlib1 = {t_z1:.0f} ms", flush=True)
print(f"T_pack(量化+zlib6+头) = {t_q + t_z:.0f} ms", flush=True)
print(f"打包后总字节 = {tot_payload:,} B（zlib6）/ {tot_pay1:,} B（zlib1）", flush=True)
if len(pb):
    print(f"单块: 量化中位 {np.median(pb[:,0]):.2f} ms, zlib6 中位 {np.median(pb[:,1]):.2f} ms, "
          f"载荷中位 {np.median(pb[:,2]):.0f} B", flush=True)
    print(f"单块最大: 量化 {pb[:,0].max():.1f} ms, zlib6 {pb[:,1].max():.1f} ms, "
          f"载荷最大 {pb[:,2].max():.0f} B", flush=True)

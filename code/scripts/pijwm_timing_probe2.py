# -*- coding: utf-8 -*-
"""PIJWM 计时探针 v2：只补测「按预算挑完再打包」的耗时。

v1 已测：整帧 457 个非空块全打包 = 825 ms（量化 200 + zlib6 626）。
v2 测：180 kB 预算下真正要发的那些块（按 value 排序装满为止）打包多久，
      以及「每源并行」时单源多久。
特征图缓存到 /tmp/pijwm_x_cache.npy，第二次跑不再过网络。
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

import zlib  # noqa: E402
from b3_core import block_grid  # noqa: E402

CACHE = "/tmp/pijwm_x_cache.npy"
BUDGET = 180000

if os.path.exists(CACHE):
    x = np.load(CACHE)
    print("特征图来自缓存", flush=True)
else:
    raise SystemExit("缺缓存，先跑 v1")

N, C, H, Wd = x.shape
blocks = block_grid(H, Wd)
print(f"x={x.shape} 块网格={len(blocks)}/源", flush=True)


def pack_one(p, level=6):
    amax = float(np.abs(p).max())
    if amax <= 0:
        return None, 0.0, 0.0
    t0 = time.perf_counter()
    q = np.clip(np.round(p / (amax / 127.0)), -127, 127).astype(np.int8)
    t1 = time.perf_counter()
    b = zlib.compress(q.tobytes(), level)
    t2 = time.perf_counter()
    return b, (t1 - t0) * 1000, (t2 - t1) * 1000


# 先算所有非空块的价值（L2）与真实字节，用于排序
cand = []
for s in range(N):
    for bi, (r0, c0, hh, ww) in enumerate(blocks):
        p = np.ascontiguousarray(x[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float32))
        amax = float(np.abs(p).max())
        if amax <= 0:
            continue
        l2 = float(np.linalg.norm(p))
        cand.append((s, bi, l2, p))
print(f"非空候选 {len(cand)} 块", flush=True)

cand.sort(key=lambda t: -t[2])
# 按 180 kB 预算贪心装入（按真实压缩字节计）
chosen = []
used = 0
t_pack_sel = 0.0
t_q_sel = t_z_sel = 0.0
nbytes_sel = 0
per_src = {}
for (s, bi, l2, p) in cand:
    b, tq, tz = pack_one(p, 6)
    if b is None:
        continue
    if used + len(b) + 5 > BUDGET:
        continue
    used += len(b) + 5
    chosen.append((s, bi, len(b) + 5))
    t_q_sel += tq
    t_z_sel += tz
    t_pack_sel += tq + tz
    nbytes_sel += len(b) + 5
    per_src[s] = per_src.get(s, 0) + tq + tz

print(f"180 kB 预算装入 {len(chosen)} 块，合计 {nbytes_sel:,} B", flush=True)
print(f"这些块的打包耗时 = {t_pack_sel:.0f} ms（量化 {t_q_sel:.0f} + zlib6 {t_z_sel:.0f}）", flush=True)
if per_src:
    vals = sorted(per_src.values())
    print(f"每源耗时：最大 {max(vals):.1f} ms，中位 {vals[len(vals)//2]:.1f} ms，"
          f"涉及 {len(per_src)} 个源", flush=True)
print(f"参考：整帧 {len(cand)} 个非空块全打包 = 825 ms（v1 实测）", flush=True)

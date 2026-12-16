# -*- coding: utf-8 -*-
"""
真实字节探针 v2：块级压缩分布 + 全图压缩，一次推理全算完。

v1 的发现（1 帧）：
  - 特征图 (11, 64, 200, 704)，掩码/置信度图 (11, 14, 100, 352)
  - 一个 12×12×64 块 INT8 = 9,216 B = 73.7 kbit，但 zlib 后只有 1,027 B = 8.2 kbit
  - 该块 70.2% 的元素为 0，所以压缩率高
  - 置信度图 INT8 全 11 源 5,420,800 B，zlib 后 1,302,528 B

v2 要做：
  1. 扫多个块（不是只挑一个），给出 zlib 后字节的分布（中位/分位/最大）
  2. 全特征图 zlib 压缩后的真实字节（全传基线）
  3. FP16 + zlib 对照
  4. 按"掩码网格 12×12 块 ↔ 特征网格 24×24"的口径另算一档
  5. 缓存首帧张量到 .npy，后续分析不用重跑推理

用法（WSL）：
  .venv/bin/python code/scripts/airv2x_real_bytes_v2.py \
      code/artifacts/airv2x_minitest_model --frames 1 \
      --out code/artifacts/real_bytes_v2.json --dump-dir code/artifacts/real_bytes_cache
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import json
import os
import sys
import time
import types
import zlib

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_m = types.ModuleType("pypcd")
_s = types.ModuleType("pypcd.pypcd")
_s.PointCloud = object
_m.pypcd = _s
sys.modules["pypcd"] = _m
sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
SEED_BASE = 20261118
_orig_getitem = _IFD.__getitem__


def _det_getitem(self, idx):
    np.random.seed(SEED_BASE + int(idx))
    return _orig_getitem(self, idx)


_IFD.__getitem__ = _det_getitem

CAP = {"x": None, "psm": None}


def install_capture():
    _fuse_orig = W.Where2comm.forward

    def fuse_patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
        if CAP["x"] is None:
            CAP["x"] = x.detach().clone()
            try:
                CAP["psm"] = [t.detach().clone() for t in psm_single]
            except Exception:
                CAP["psm"] = None
        return _fuse_orig(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    W.Where2comm.forward = fuse_patched


def q_int8(t):
    a = t.float()
    amax = float(a.abs().max())
    if amax <= 0:
        return a.clone().to(torch.int8), 1.0
    scale = amax / 127.0
    q = torch.clamp(torch.round(a / scale), -127, 127).to(torch.int8)
    return q, scale


def zl(b):
    return len(zlib.compress(b, 6))


def stats(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return {}
    def pct(p):
        return v[min(n - 1, int(round(p * (n - 1))))]
    return {
        "n": n, "min": v[0], "p10": pct(0.10), "p50": pct(0.50),
        "p90": pct(0.90), "max": v[-1], "mean": round(sum(v) / n, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/real_bytes_v2.json")
    ap.add_argument("--dump-dir", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/real_bytes_cache")
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_capture()

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    for i, batch in enumerate(dl):
        if i >= args.frames:
            break
        with torch.no_grad():
            inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)

    x = CAP["x"]            # (11, 64, 200, 704)
    psm0 = CAP["psm"][0] if CAP["psm"] else None
    L, C, Hx, Wx = x.shape
    rep = {"shapes": {"x": list(x.shape), "psm": list(psm0.shape) if psm0 is not None else None}}

    # ---------- 1) 块级：特征网格 12×12，多块分布 ----------
    def block_sizes(feat, blk):
        Hs, Ws = feat.shape[1], feat.shape[2]
        out = {"int8_raw": [], "int8_zl": [], "fp16_zl": [], "fp32_zl": [], "zero_frac": []}
        for r in range(0, Hs - blk + 1, blk):
            for c in range(0, Ws - blk + 1, blk):
                p = feat[:, r:r + blk, c:c + blk].contiguous()
                out["zero_frac"].append(float((p == 0).float().mean()))
                q8, _ = q_int8(p)
                b8 = q8.numpy().tobytes()
                out["int8_raw"].append(len(b8))
                out["int8_zl"].append(zl(b8))
                p16 = p.to(torch.float16)
                out["fp16_zl"].append(zl(p16.numpy().tobytes()))
                out["fp32_zl"].append(zl(p.numpy().astype(np.float32).tobytes()))
        return out

    src = 1 if L > 1 else 0
    feat = x[src]                                  # (C, Hx, Wx)
    b12 = block_sizes(feat, 12)
    rep["block_feature_grid_12x12"] = {
        "resolution_note": "块定义在特征网格（0.4 m/格）上，12×12 特征格",
        "int8_raw_bytes": stats(b12["int8_raw"]),
        "int8_zlib_bytes": stats(b12["int8_zl"]),
        "fp16_zlib_bytes": stats(b12["fp16_zl"]),
        "fp32_zlib_bytes": stats(b12["fp32_zl"]),
        "zero_fraction": stats(b12["zero_frac"]),
        "int8_zlib_kbit_p50": round(stats(b12["int8_zl"])["p50"] * 8 / 1000, 1),
        "int8_zlib_kbit_max": round(stats(b12["int8_zl"])["max"] * 8 / 1000, 1),
    }

    # ---------- 2) 块级：掩码网格 12×12（= 特征 24×24） ----------
    b24 = block_sizes(feat, 24)
    rep["block_mask_grid_12x12"] = {
        "resolution_note": "块定义在掩码网格（0.8 m/格）上，对应特征 24×24 格",
        "int8_raw_bytes": stats(b24["int8_raw"]),
        "int8_zlib_bytes": stats(b24["int8_zl"]),
        "fp16_zlib_bytes": stats(b24["fp16_zl"]),
        "zero_fraction": stats(b24["zero_frac"]),
        "int8_zlib_kbit_p50": round(stats(b24["int8_zl"])["p50"] * 8 / 1000, 1),
    }

    # ---------- 3) 全图压缩（全传基线真值） ----------
    t0 = time.time()
    q8_all, _ = q_int8(x)
    n_remote = max(L - 1, 0)
    q8_remote = q8_all[1:] if n_remote > 0 else q8_all
    raw8 = q8_remote.numpy().tobytes()
    z8 = zl(raw8)
    el8 = time.time() - t0
    rep["full_transmit"] = {
        "n_remote_sources": int(n_remote),
        "int8_raw_bytes": len(raw8),
        "int8_raw_mib": round(len(raw8) / 1048576, 2),
        "int8_zlib_bytes": z8,
        "int8_zlib_mib": round(z8 / 1048576, 2),
        "int8_zlib_ratio": round(len(raw8) / max(z8, 1), 2),
        "encode_seconds": round(el8, 2),
        "psm_int8_bytes": int(psm0.numel() * 4 // 4) if psm0 is not None else None,
        "psm_zlib_bytes": zl(q_int8(psm0)[0].numpy().tobytes()) if psm0 is not None else None,
    }
    if psm0 is not None:
        rep["full_transmit"]["psm_int8_mib"] = round(psm0.numel() / 1048576, 2)
        rep["full_transmit"]["psm_zlib_mib"] = round(
            rep["full_transmit"]["psm_zlib_bytes"] / 1048576, 2)

    # ---------- 4) 缓存 ----------
    os.makedirs(args.dump_dir, exist_ok=True)
    np.save(os.path.join(args.dump_dir, "feat_src1.npy"), feat.numpy())
    if psm0 is not None:
        np.save(os.path.join(args.dump_dir, "psm.npy"), psm0.numpy())
    rep["cache"] = {"dir": args.dump_dir,
                    "feat_shape": list(feat.shape),
                    "psm_shape": list(psm0.shape) if psm0 is not None else None}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

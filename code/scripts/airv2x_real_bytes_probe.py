# -*- coding: utf-8 -*-
"""
真实字节探针 v1：量清 Where2comm 在 AirV2X 上到底传什么、多少字节。

背景：项目档案里的字节数全部是「特征图 100×352×64 的 FP32 换算」，从未把
置信度图（psm_single）算作上行开销。而 Where2comm 的机制是：发送端先传置信度图，
接收端据此算掩码再请求特征。所以置信度图是真实存在的空口字节。

本脚本只做测量，不改任何逻辑：
  1. 记录 psm_single / x（第 0 层特征）/ mask 的真实形状与 dtype
  2. 对置信度图做 FP32 / FP16 / INT8 三种量化的字节与误差
  3. 对一个 12×12×64 特征块做 FP32 往返、INT8 往返、zlib 压缩，记录字节与耗时
  4. 把整帧置信度图与特征图分别统计：全传字节、单块字节

用法（WSL，仓库根 /mnt/d/shen/PKU/PIJWM）：
  .venv/bin/python code/scripts/airv2x_real_bytes_probe.py \
      code/artifacts/airv2x_minitest_model --frames 2 \
      --out code/artifacts/real_bytes_probe.json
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
from opencood.utils import common_utils  # noqa: E402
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

SHAPES = {"psm": [], "x": [], "mask": [], "record_len": []}
CAPTURED = {"psm": [], "x0": [], "mask": []}


def install_capture(keep_frames):
    """抓 psm_single 与第 0 层特征。"""
    _comm_orig = W.Communication.forward

    def comm_patched(self, batch_confidence_maps, B):
        for b in range(len(batch_confidence_maps)):
            t = batch_confidence_maps[b]
            SHAPES["psm"].append({"shape": list(t.shape), "dtype": str(t.dtype)})
        masks, rates = _comm_orig(self, batch_confidence_maps, B)
        SHAPES["mask"].append({"shape": list(masks.shape), "dtype": str(masks.dtype)})
        if len(CAPTURED["psm"]) < keep_frames:
            CAPTURED["psm"].append([t.detach().clone() for t in batch_confidence_maps])
            CAPTURED["mask"].append(masks.detach().clone())
        return masks, rates

    W.Communication.forward = comm_patched

    _fuse_orig = W.Where2comm.forward

    def fuse_patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
        SHAPES["x"].append({"shape": list(x.shape), "dtype": str(x.dtype)})
        SHAPES["record_len"].append([int(v) for v in record_len])
        if len(CAPTURED["x0"]) < keep_frames:
            CAPTURED["x0"].append(x.detach().clone())
        return _fuse_orig(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    W.Where2comm.forward = fuse_patched


def quant_int8(t):
    """对称 INT8 量化（per-tensor scale），返回 (反量化张量, scale)。"""
    a = t.detach().float()
    amax = float(a.abs().max())
    if amax <= 0:
        return a.clone(), 1.0
    scale = amax / 127.0
    q = torch.clamp(torch.round(a / scale), -127, 127).to(torch.int8)
    return q.float() * scale, scale


def bytes_fp32(t):
    return int(t.numel() * 4)


def bytes_fp16(t):
    return int(t.numel() * 2)


def bytes_int8(t):
    return int(t.numel())


def zlib_len(arr_bytes):
    return len(zlib.compress(arr_bytes, 6))


def rel_err(a, b):
    d = (a - b).abs().max().item()
    s = a.abs().max().item()
    return d / s if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--blk", type=int, default=12)
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/real_bytes_probe.json")
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_capture(keep_frames=1)

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)

    t0 = time.time()
    for i, batch in enumerate(dl):
        if i >= args.frames:
            break
        with torch.no_grad():
            inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    infer_s = time.time() - t0

    rep = {
        "model_dir": args.model_dir,
        "frames_run": min(args.frames, len(SHAPES["x"])),
        "infer_seconds": round(infer_s, 2),
        "shapes": {
            "psm_first": SHAPES["psm"][0] if SHAPES["psm"] else None,
            "psm_n_sources": len(SHAPES["psm"]),
            "x_first": SHAPES["x"][0] if SHAPES["x"] else None,
            "mask_first": SHAPES["mask"][0] if SHAPES["mask"] else None,
            "record_len_first": SHAPES["record_len"][0] if SHAPES["record_len"] else None,
        },
    }

    if not CAPTURED["psm"] or not CAPTURED["x0"]:
        rep["error"] = "未捕获到张量"
        json.dump(rep, open(args.out, "w"), ensure_ascii=False, indent=2)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return

    psm_list = CAPTURED["psm"][0]          # [(L, 2, H, W)]
    x0 = CAPTURED["x0"][0]                 # (sum_L, C, H, W)
    psm = psm_list[0]
    L, A, H, Wd = psm.shape
    n_src_all, C, Hx, Wx = x0.shape

    rep["tensor_facts"] = {
        "n_remote_sources_with_psm": int(L),
        "psm_shape": [int(L), int(A), int(H), int(Wd)],
        "psm_values_total": int(psm.numel()),
        "feature_shape": [int(n_src_all), int(C), int(Hx), int(Wx)],
        "feature_values_total": int(x0.numel()),
        "blk_grid": [int(Hx // args.blk), int(Wx // args.blk)],
    }

    # ---------- 1) 置信度图（上行元数据）真实字节 ----------
    t = psm
    t_int8, s8 = quant_int8(t)
    psm_stats = {
        "per_source_values": int(A * H * Wd),
        "total_values_all_sources": int(t.numel()),
        "fp32_bytes_all": bytes_fp32(t),
        "fp16_bytes_all": bytes_fp16(t),
        "int8_bytes_all": bytes_int8(t),
        "int8_rel_err_max": round(rel_err(t, t_int8), 6),
        "int8_scale": round(s8, 8),
        "zlib_fp32_all": zlib_len(t.numpy().astype(np.float32).tobytes()),
        "zlib_int8_all": zlib_len(t_int8.numpy().astype(np.int8).tobytes()),
        "kbit_int8_all": round(bytes_int8(t) * 8 / 1000, 1),
        "kbit_int8_per_source": round(bytes_int8(t) / L * 8 / 1000, 1),
    }
    rep["confidence_map_metadata"] = psm_stats

    # ---------- 2) 一个 12×12×64 特征块的真实字节 ----------
    blk = args.blk
    # 取第一个远端源（索引 1；索引 0 是 ego，不传）
    src = 1 if n_src_all > 1 else 0
    feat = x0[src]                                     # (C, Hx, Wx)
    r0, c0 = 0, 0
    # 选一个非零响应最多的块，避免量到全零块
    best, best_key = -1.0, (0, 0)
    for rr in range(0, Hx - blk + 1, blk):
        for cc in range(0, Wx - blk + 1, blk):
            v = float(feat[:, rr:rr + blk, cc:cc + blk].abs().mean())
            if v > best:
                best, best_key = v, (rr, cc)
    r0, c0 = best_key
    patch = feat[:, r0:r0 + blk, c0:c0 + blk].contiguous()

    tt0 = time.time()
    raw = patch.numpy().astype(np.float32).tobytes()
    rt = np.frombuffer(raw, dtype=np.float32).reshape(patch.shape)
    rt_back = torch.from_numpy(rt.copy())
    fp32_roundtrip_s = time.time() - tt0
    fp32_exact = bool(torch.equal(patch, rt_back))

    tt0 = time.time()
    p_int8, ps8 = quant_int8(patch)
    int8_err = rel_err(patch, p_int8)
    int8_s = time.time() - tt0

    raw_i8 = torch.clamp(torch.round(patch / max(ps8, 1e-12)), -127, 127).to(torch.int8).numpy()
    blk_stats = {
        "block_index_rc": [int(r0), int(c0)],
        "block_shape": [int(blk), int(blk), int(C)],
        "values_per_block": int(patch.numel()),
        "fp32_bytes": bytes_fp32(patch),
        "int8_bytes": bytes_int8(patch),
        "int8_kbit": round(bytes_int8(patch) * 8 / 1000, 1),
        "fp32_roundtrip_exact": fp32_exact,
        "fp32_roundtrip_seconds": round(fp32_roundtrip_s, 5),
        "int8_rel_err_max": round(int8_err, 6),
        "int8_quant_seconds": round(int8_s, 5),
        "zlib_int8_bytes": zlib_len(raw_i8.tobytes()),
        "zlib_int8_kbit": round(zlib_len(raw_i8.tobytes()) * 8 / 1000, 1),
        "zlib_fp32_bytes": zlib_len(raw),
        "block_mean_abs": round(float(patch.abs().mean()), 6),
        "n_zero_fraction": round(float((patch == 0).float().mean()), 4),
    }
    rep["feature_block"] = blk_stats

    # ---------- 3) 全传口径（按真实通道数重算） ----------
    remote = max(n_src_all - 1, 0)
    per_src_feat_int8 = C * Hx * Wx
    rep["full_transmit_recompute"] = {
        "n_remote_sources": int(remote),
        "feature_bytes_per_source_int8": int(per_src_feat_int8),
        "feature_bytes_all_sources_int8": int(per_src_feat_int8 * remote),
        "feature_mib_all_sources_int8": round(per_src_feat_int8 * remote / 1048576, 2),
        "psm_bytes_all_sources_int8": int(bytes_int8(t)),
        "psm_plus_feat_mib_int8": round((per_src_feat_int8 * remote + bytes_int8(t)) / 1048576, 2),
        "psm_share_of_total_pct": round(
            100.0 * bytes_int8(t) / max(per_src_feat_int8 * remote + bytes_int8(t), 1), 2),
        "note": "psm 只按一次全源计，未含协议头与重传",
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

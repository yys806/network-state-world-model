# -*- coding: utf-8 -*-
"""任务 B1/B2：理想链路闭环（恒等 + 量化）。

在 Where2comm 融合入口拦截特征 x (L, 64, 200, 704)，按模式替换后继续走完推理与评测。

模式：
  identity     —— B1：按 19.2 m 块（特征 48×48，边缘补零）切块再拼回，验证切拼无损
  int8_blk     —— B2：逐块 INT8 量化→解量化（块内最大绝对值缩放）
  int8_global  —— 对照：全图统一缩放
  fp32_blk     —— 对照：只切拼、浮点原样（与 identity 等价，用于确认切拼本身不改值）

输出：AP@0.3/0.5/0.7、特征哈希、块字节统计。

用法（WSL）：
  bash code/scripts/run_ideal_link_wsl.sh --model code/artifacts/airv2x_minitest_model --frames 4
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import hashlib
import json
import os
import sys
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
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402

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

BLK = 48                    # 特征格边长（48 × 0.4 m = 19.2 m）
MODE = "identity"
STATS = {}
DUMP_DIR = None


def sha(t):
    return hashlib.sha1(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def _blocks(x):
    """按 48×48 切块（边缘补零），产出 (l, r0, c0, hh, ww, patch)。"""
    L, C, H, Wd = x.shape
    for l in range(L):
        for r0 in range(0, H, BLK):
            for c0 in range(0, Wd, BLK):
                hh = min(BLK, H - r0)
                ww = min(BLK, Wd - c0)
                yield l, r0, c0, hh, ww


def roundtrip(x):
    """切块→拼回（边缘按有效区裁回），保持 float32 位模式。"""
    out = torch.zeros_like(x)
    for l, r0, c0, hh, ww in _blocks(x):
        out[l, :, r0:r0 + hh, c0:c0 + ww] = x[l, :, r0:r0 + hh, c0:c0 + ww]
    return out


def qdq_blocks(x):
    """逐块 INT8 量化→解量化，同时统计压缩字节。"""
    out = torch.zeros_like(x)
    sizes, zeros = [], []
    for l, r0, c0, hh, ww in _blocks(x):
        p = x[l, :, r0:r0 + hh, c0:c0 + ww]
        amax = float(p.abs().max())
        if amax <= 0:
            sizes.append(0)
            zeros.append(1.0)
            continue
        scale = amax / 127.0
        q = torch.clamp(torch.round(p / scale), -127, 127).to(torch.int8)
        out[l, :, r0:r0 + hh, c0:c0 + ww] = q.float() * scale
        sizes.append(len(zlib.compress(q.numpy().tobytes(), 6)))
        zeros.append(float((p == 0).float().mean()))
    STATS["block_bytes"] = sizes
    STATS["block_zero_frac"] = zeros
    return out


def qdq_global(x):
    amax = float(x.abs().max())
    if amax <= 0:
        return x.clone()
    scale = amax / 127.0
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q.float() * scale


def install_hook():
    _fuse = W.Where2comm.forward

    def patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
        global STATS
        if MODE == "identity":
            recon = roundtrip(x)
            STATS["hash_in"] = sha(x)
            STATS["hash_out"] = sha(recon)
            STATS["bit_identical"] = STATS["hash_in"] == STATS["hash_out"]
            x = recon
        elif MODE == "int8_blk":
            STATS["hash_in"] = sha(x)
            x = qdq_blocks(x)
            STATS["hash_out"] = sha(x)
        elif MODE == "int8_global":
            STATS["hash_in"] = sha(x)
            x = qdq_global(x)
            STATS["hash_out"] = sha(x)
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    W.Where2comm.forward = patched


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run_mode(mode, ds, model, max_frames):
    global MODE, STATS
    MODE, STATS = mode, {}
    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    thrs = [0.3, 0.5, 0.7]
    rec = {t: [] for t in thrs}
    n_gt, frames, preds = 0, 0, []
    for i, batch in enumerate(dl):
        if max_frames and i >= max_frames:
            break
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        n_gt += len(G)
        frames += 1
        if pb is None or len(pb) == 0:
            preds.append(hashlib.sha1(b"empty").hexdigest())
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        preds.append(hashlib.sha1(P.tobytes() + S.tobytes()).hexdigest())
        if DUMP_DIR:
            os.makedirs(DUMP_DIR, exist_ok=True)
            np.savez(os.path.join(DUMP_DIR, f"{mode}_f{i:03d}.npz"),
                     gt_all=np.asarray(gb.detach().cpu().numpy(), dtype=np.float32),
                     boxes=np.asarray(P, dtype=np.float32),
                     scores=np.asarray(S, dtype=np.float32),
                     gt=np.asarray(G, dtype=np.float32))
        dp = list(common_utils.convert_format(P))
        gp = list(common_utils.convert_format(G))
        M = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b in range(len(G)):
                M[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])
        order = np.argsort(-S)
        for t in thrs:
            used = set()
            for a in order:
                b = int(np.argmax(M[a]))
                if M[a, b] >= t and b not in used:
                    used.add(b)
                    rec[t].append((float(S[a]), 1))
                else:
                    rec[t].append((float(S[a]), 0))
    aps = {}
    for t in thrs:
        r = sorted(rec[t], key=lambda x: -x[0])
        if not r:
            aps[t] = 0.0
            continue
        tp = np.cumsum([x[1] for x in r])
        fp = np.cumsum([1 - x[1] for x in r])
        aps[t] = voc_ap(tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1e-9))

    res = {"mode": mode, "frames": frames, "n_gt": n_gt,
           "ap@0.3": aps[0.3], "ap@0.5": aps[0.5], "ap@0.7": aps[0.7],
           "hash_in": STATS.get("hash_in"), "hash_out": STATS.get("hash_out"),
           "bit_identical": STATS.get("bit_identical"),
           "preds_sha1": hashlib.sha1("".join(preds).encode()).hexdigest()}
    if "block_bytes" in STATS:
        b = sorted(STATS["block_bytes"])
        res["block_bytes"] = {"n": len(b), "p50": b[len(b) // 2], "p90": b[int(0.9 * (len(b) - 1))],
                              "max": b[-1],
                              "p50_kbit": round(b[len(b) // 2] * 8 / 1000, 1)}
        z = sorted(STATS["block_zero_frac"])
        res["block_zero_frac_p50"] = round(z[len(z) // 2], 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--modes", default="identity,int8_blk,int8_global")
    ap.add_argument("--dump-boxes", default="")
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/ideal_link.json")
    a = ap.parse_args()
    global DUMP_DIR
    DUMP_DIR = a.dump_boxes or None

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    with open(os.path.join(a.model, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(a.model, model, 16)
    model.eval()
    install_hook()

    out = {"modes": {}}
    base = None
    for mode in [m.strip() for m in a.modes.split(",") if m.strip()]:
        r = run_mode(mode, ds, model, a.frames)
        out["modes"][mode] = r
        print(f"[{mode}] AP@0.3={r['ap@0.3']:.4f} AP@0.5={r['ap@0.5']:.4f} "
              f"AP@0.7={r['ap@0.7']:.4f} frames={r['frames']} bit_id={r['bit_identical']}")
        if base is None:
            base = r
        elif base["frames"] == r["frames"]:
            r["d_ap0.5_vs_identity"] = round(r["ap@0.5"] - base["ap@0.5"], 6)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"已写 {a.out}")


if __name__ == "__main__":
    main()

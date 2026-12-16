# -*- coding: utf-8 -*-
"""
第 1 步：AirV2X 同步端点验收（按 GPT-2026-11-18 的规格）。

三组对齐 + 一个接口测试，全部作用于同一批帧、同一 GT、同一权重：
  orig      出厂配置（threshold=0.01，已实测为全放行）
  full      显式全传（掩码强制全 1）
  ego       零远端包（只留 ego，其余源特征置零）
  drop      从某一个远端源里挖掉一个 10 m 块，其余保留

报：BEV AP@0.3/0.5/0.7、每帧有效远端数、各源掩码放行率、掩码非零格数（字节代理）。

验收：
  A. orig 复现 0.3762
  B. full 与 orig 逐帧预测完全一致（证明出厂配置确实是全传）
  C. ego 明显低于 full（证明远端真的在起作用）
  D. drop 后其余块的放行率不变、且预测只局部变化（证明丢一块不会连坐）

用法（WSL）：
  python airv2x_endpoint_verify.py <model_dir> [--frames N]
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

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_m = types.ModuleType("pypcd"); _s = types.ModuleType("pypcd.pypcd"); _s.PointCloud = object
_m.pypcd = _s; sys.modules["pypcd"] = _m; sys.modules["pypcd.pypcd"] = _s
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa: E402
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD)
from opencood.models.where2comm_modules import where2comm_fuse as W  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

# ==== 确定性输入：按样本索引固定 np.random 种子 ====
# 上游 shuffle_points() 用未设种子的全局 np.random.permutation，第二遍迭代点云顺序就变，
# 体素化结果跟着变，最终预测不同。这里按 idx 固定种子，保证同一帧每次输入完全一致。
_orig_getitem = _IFD.__getitem__


def _det_getitem(self, idx):
    np.random.seed(SEED_BASE + int(idx))
    return _orig_getitem(self, idx)


_IFD.__getitem__ = _det_getitem

MODE = "orig"
SEED_BASE = 20261118
DROP_AGENT = 1
DROP_R0, DROP_C0, DROP_SZ = 44, 170, 12
STATS = []


def _patch_masks(m):
    """按 MODE 改写掩码。m: (L,1,H,W)"""
    if MODE == "full":
        return torch.ones_like(m)
    if MODE == "ego":
        out = torch.zeros_like(m)
        out[0] = 1.0
        return out
    if MODE == "drop":
        out = m.clone()
        if DROP_AGENT < out.shape[0]:
            r0, c0, sz = DROP_R0, DROP_C0, DROP_SZ
            out[DROP_AGENT, :, r0:r0 + sz, c0:c0 + sz] = 0.0
        return out
    return m


def install_hook():
    _orig = W.Communication.forward

    def patched(self, batch_confidence_maps, B):
        masks, rates = _orig(self, batch_confidence_maps, B)
        masks = _patch_masks(masks)
        with torch.no_grad():
            mm = masks.detach()
            L = mm.shape[0]
            per = [float(mm[i].mean()) for i in range(L)]
            ones = [int(mm[i].sum().item()) for i in range(L)]
            STATS.append({
                "mode": MODE,
                "L": L,
                "per_agent_rate": per,
                "ones": ones,
                "total_cells": int(mm[0].numel()),
                "effective_remote": int(sum(1 for i in range(1, L) if ones[i] > 0)),
            })
        return masks, rates

    W.Communication.forward = patched


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run_mode(mode, ds, model, hypes, max_frames):
    global MODE, STATS
    MODE = mode
    STATS = []
    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    thrs = [0.3, 0.5, 0.7]
    rec = {t: [] for t in thrs}
    n_gt = 0
    frame_preds = []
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
        if pb is None or len(pb) == 0:
            frame_preds.append(hashlib.sha1(b"empty").hexdigest())
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        h = hashlib.sha1(P.tobytes() + S.tobytes()).hexdigest()
        frame_preds.append(h)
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

    eff = [s["effective_remote"] for s in STATS]
    per_agent = STATS[-1]["per_agent_rate"] if STATS else []
    ones_total = sum(sum(s["ones"][1:]) for s in STATS) if STATS else 0
    return {
        "mode": mode,
        "n_gt": n_gt,
        "frames": len(frame_preds),
        "ap@0.3": aps[0.3], "ap@0.5": aps[0.5], "ap@0.7": aps[0.7],
        "effective_remote_mean": float(np.mean(eff)) if eff else 0.0,
        "per_agent_rate_last": [round(x, 4) for x in per_agent],
        "remote_ones_total": ones_total,
        "preds": frame_preds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--modes", type=str, default="orig,full,ego,drop")
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.manual_seed(0)
        np.random.seed(0)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("已开确定性算法（warn_only=True，遇不支持算子只告警不中断）")

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_hook()

    results = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        print(f"\n{'='*60}\n跑 {mode}\n{'='*60}", flush=True)
        r = run_mode(mode, ds, model, hypes, args.frames)
        results.setdefault(mode, []).append(r)
        print(f"  AP@0.3 {r['ap@0.3']:.4f}  AP@0.5 {r['ap@0.5']:.4f}  "
              f"AP@0.7 {r['ap@0.7']:.4f}  GT {r['n_gt']}", flush=True)
        print(f"  有效远端(均) {r['effective_remote_mean']:.1f}  "
              f"末帧各源放行率 {r['per_agent_rate_last']}", flush=True)
        print(f"  远端放行格合计 {r['remote_ones_total']}", flush=True)

    print(f"\n{'='*60}\n验收判决\n{'='*60}")
    for k, v in results.items():
        for i, r in enumerate(v):
            print(f"  [{k}#{i}] AP@0.3 {r['ap@0.3']:.4f} @0.5 {r['ap@0.5']:.4f} @0.7 {r['ap@0.7']:.4f}")
    if len(results) == 1 and len(list(results.values())[0]) == 2:
        a, b = results[list(results.keys())[0]]
        n = min(len(a["preds"]), len(b["preds"]))
        eq = all(a["preds"][i] == b["preds"][i] for i in range(n))
        print(f"\n  同配置两次预测哈希一致：{'是（确定性）' if eq else '否（存在随机性）'}")
        print(f"  逐帧哈希：{[a['preds'][i][:8] for i in range(n)]}")
        print(f"           {[b['preds'][i][:8] for i in range(n)]}")
        return
    o = results["orig"][0]
    print(f"A. orig AP@0.5 = {o['ap@0.5']:.4f}（目标 0.3762，10 帧全量时）")
    n = min(len(o["preds"]), len(results["full"][0]["preds"]))
    same = (n > 0) and all(o["preds"][i] == results["full"][0]["preds"][i] for i in range(n))
    print(f"B. full 与 orig 逐帧预测一致：{'是' if same else '否'}")
    print(f"C. ego AP@0.5 = {results['ego']['ap@0.5']:.4f} "
          f"（vs full {results['full']['ap@0.5']:.4f}，"
          f"差 {results['full']['ap@0.5']-results['ego']['ap@0.5']:+.4f}）")
    d = results["drop"][0]
    print(f"D. drop 有效远端 {d['effective_remote_mean']:.1f}（应等于 full 的 "
          f"{results['full']['effective_remote_mean']:.1f}）")
    print(f"   drop 各源放行率 {d['per_agent_rate_last']}")
    print(f"   full 各源放行率 {results['full']['per_agent_rate_last']}")
    print(f"   drop 放行格 {d['remote_ones_total']} vs full {results['full']['remote_ones_total']}"
          f"（差 {results['full']['remote_ones_total']-d['remote_ones_total']}，应≈144）")

    out = {k: [{kk: vv for kk, vv in r.items() if kk != "preds"} for r in v] for k, v in results.items()}
    out["verdict"] = {"full_eq_orig": bool(same)}
    with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/endpoint_verify.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n已写 code/artifacts/endpoint_verify.json")


if __name__ == "__main__":
    main()

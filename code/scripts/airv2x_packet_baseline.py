# -*- coding: utf-8 -*-
"""
第 2 步：AirV2X 同帧包粒度曲线（按 GPT-2026-11-18 规格）。

包定义：(远端源 ID, BEV 块, 观测帧)，块 = 12×12 格 = 9.6 m（0.8 m/格）。
网格 100×352 → 9 行 × 30 列块（末行/末列不足 12 格的按真实格数计费）。
ego 本地特征计 0 字节，恒全放行。

策略：
  whole  整源：按「该源置信度之和 ÷ 整源字节」降序，整份装入，装不下就跳过
  block  同块 Top-K：按「块内置信度之和 ÷ 块字节」降序，按序装入能容纳的完整块
  none   零远端（下界）
  full   全传（上界）

预算：该帧全部有效远端的全传字节 × 比例；字节 = 放行格 × 64 通道 × 4 字节。

用法（WSL）：
  python airv2x_packet_baseline.py <model_dir> --strategy block --ratios 0.1,0.3,0.6
  python airv2x_packet_baseline.py <model_dir> --strategy whole --ratios 0.1,0.3,0.6
  # 等花费配对：把上面 whole 每帧实际放行格数当上限
  python airv2x_packet_baseline.py <model_dir> --strategy block --equal_cost whole_cells.json
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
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

SEED_BASE = 20261118
_orig_getitem = _IFD.__getitem__


def _det_getitem(self, idx):
    np.random.seed(SEED_BASE + int(idx))
    return _orig_getitem(self, idx)


_IFD.__getitem__ = _det_getitem

BLK = 12
STRATEGY = "block"
RATIO = 0.3
EQUAL_COST = None          # 每帧格数上限（等花费配对用）
RATIO_BY_FRAME = None      # 每帧比例（等比例用）
FRAME_I = 0
CHANNELS = 64
REC = []


def block_grid(H, W, b=BLK):
    """返回 [(r0, r1, c0, c1)]，末块可不足 b。"""
    out = []
    for r0 in range(0, H, b):
        for c0 in range(0, W, b):
            out.append((r0, min(r0 + b, H), c0, min(c0 + b, W)))
    return out


def select_mask(m, conf):
    """m: (L,1,H,W) 原始掩码；conf: (L,1,H,W) 置信度。返回新掩码与记账。"""
    L, _, H, Wd = m.shape
    device = m.device
    out = torch.zeros_like(m)
    out[0] = 1.0                      # ego 恒全放行，0 字节
    if L <= 1 or STRATEGY == "none":
        return out, {"remote_cells": 0, "n_src": 0, "n_blk": 0}

    blocks = block_grid(H, Wd, BLK)   # 显式传参：默认参数在函数定义时就绑死了 BLK=12
    cells_per_full_blk = BLK * BLK
    c = conf[:, 0]                    # (L,H,W)
    full_cells_per_src = H * Wd
    total_remote = (L - 1) * full_cells_per_src

    if STRATEGY == "full":
        out[1:] = 1.0
        return out, {"remote_cells": total_remote, "n_src": L - 1, "n_blk": (L - 1) * len(blocks)}

    # 预算（格数）
    if EQUAL_COST is not None:
        cap = EQUAL_COST[min(FRAME_I, len(EQUAL_COST) - 1)]
    else:
        cap = int(round(RATIO * total_remote))

    if STRATEGY == "whole":
        # 每源总分 / 整源字节 → 等价于按总置信度降序
        scores = []
        for s in range(1, L):
            tot = float(c[s].sum())
            scores.append((tot / full_cells_per_src, -s, s))
        scores.sort(key=lambda x: (-x[0], x[1]))
        used = 0
        n_src = 0
        for _, _, s in scores:
            if used + full_cells_per_src <= cap:
                out[s] = 1.0
                used += full_cells_per_src
                n_src += 1
        return out, {"remote_cells": used, "n_src": n_src, "n_blk": n_src * len(blocks)}

    # block Top-K
    cand = []
    for s in range(1, L):
        for bi, (r0, r1, c0, c1) in enumerate(blocks):
            nb = (r1 - r0) * (c1 - c0)
            tot = float(c[s, r0:r1, c0:c1].sum())
            cand.append((tot / nb, -s, bi, -r0, -c0, s, r0, r1, c0, c1, nb))
    cand.sort(key=lambda x: (-x[0], x[1], x[2], x[3], x[4]))
    used = 0
    n_blk = 0
    for _, _, _, _, _, s, r0, r1, c0, c1, nb in cand:
        if used + nb <= cap:
            out[s, :, r0:r1, c0:c1] = 1.0
            used += nb
            n_blk += 1
    return out, {"remote_cells": used, "n_src": -1, "n_blk": n_blk}


def install_hook():
    _orig = W.Communication.forward

    def patched(self, batch_confidence_maps, B):
        masks, rates = _orig(self, batch_confidence_maps, B)
        with torch.no_grad():
            # 置信度：sigmoid 后取通道最大，与源码一致（平滑前）
            confs = []
            for b in range(B):
                cm = batch_confidence_maps[b].sigmoid().max(dim=1, keepdim=True)[0]
                confs.append(cm)
            conf = torch.cat(confs, dim=0) if len(confs) > 1 else confs[0]
            new, info = select_mask(masks, conf)
            REC.append(info)
        return new, rates

    W.Communication.forward = patched


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run(strategy, ratio, equal_cost, ds, model, max_frames, tag):
    global STRATEGY, RATIO, EQUAL_COST, REC, FRAME_I
    STRATEGY, RATIO, EQUAL_COST = strategy, ratio, equal_cost
    REC = []
    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    thrs = [0.3, 0.5, 0.7]
    rec = {t: [] for t in thrs}
    n_gt = 0
    cells_per_frame = []
    srcs, blks = [], []
    for i, batch in enumerate(dl):
        if max_frames and i >= max_frames:
            break
        FRAME_I = i
        n_before = len(REC)
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        if len(REC) > n_before:
            cells_per_frame.append(REC[-1]["remote_cells"])
            if REC[-1]["n_src"] >= 0:
                srcs.append(REC[-1]["n_src"])
            blks.append(REC[-1]["n_blk"])
        else:
            cells_per_frame.append(0)
        pb, ps, gb = out[0], out[1], out[3]
        if gb is None:
            continue
        G = common_utils.torch_tensor_to_numpy(gb)
        n_gt += len(G)
        if pb is None or len(pb) == 0:
            continue
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        dp = list(common_utils.convert_format(P))
        gp = list(common_utils.convert_format(G))
        M = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b2 in range(len(G)):
                M[a, b2] = float(common_utils.compute_iou(dp[a], [gp[b2]])[0])
        order = np.argsort(-S)
        for t in thrs:
            used = set()
            for a in order:
                b2 = int(np.argmax(M[a]))
                if M[a, b2] >= t and b2 not in used:
                    used.add(b2)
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

    cells = float(np.mean(cells_per_frame)) if cells_per_frame else 0
    row = {
        "tag": tag, "strategy": strategy, "blk": BLK,
        "ratio": ratio if equal_cost is None else None,
        "equal_cost": equal_cost is not None,
        "ap@0.3": aps[0.3], "ap@0.5": aps[0.5], "ap@0.7": aps[0.7],
        "cells_per_frame": cells,
        "bytes_per_frame": cells * CHANNELS * 4,
        "n_src": float(np.mean(srcs)) if srcs else 0,
        "n_blk": float(np.mean(blks)) if blks else 0,
        "cells_per_frame_list": [int(x) for x in cells_per_frame],
        "n_gt": n_gt,
    }
    print(f"[{tag}] AP@0.5 {aps[0.5]:.4f}  @0.3 {aps[0.3]:.4f}  @0.7 {aps[0.7]:.4f}  "
          f"格/帧 {cells:.0f}  字节/帧 {cells*CHANNELS*4/1024:.0f} KiB  "
          f"源 {row['n_src']:.1f}  块 {row['n_blk']:.0f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--strategy", default="block", choices=["block", "whole", "none", "full"])
    ap.add_argument("--ratios", default="0.1,0.3,0.6")
    ap.add_argument("--equal_cost", default="")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/packet_curve.json")
    ap.add_argument("--blk", type=int, default=12)
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
    global CHANNELS, BLK
    BLK = int(args.blk)
    try:
        CHANNELS = int(hypes["model"]["args"]["where2com_fusion"]["num_filters"][0])
    except Exception:
        CHANNELS = 64

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_hook()

    rows = []
    if args.equal_cost:
        ec = json.load(open(args.equal_cost))
        cells = ec["cells_per_frame_list"]
        rows.append(run(args.strategy, None, cells, ds, model, args.frames,
                        f"{args.strategy}@equal({ec['tag']})"))
    else:
        for r in [float(x) for x in args.ratios.split(",") if x.strip()]:
            rows.append(run(args.strategy, r, None, ds, model, args.frames,
                            f"{args.strategy}@{r}"))

    old = []
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
        except Exception:
            old = []
    json.dump(old + rows, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已写 {args.out}（累计 {len(old)+len(rows)} 条）")

    # 等花费配对用：导出整源每帧格数
    if args.strategy == "whole" and not args.equal_cost:
        for r in rows:
            p = f"/mnt/d/shen/PKU/PIJWM/code/artifacts/whole_cells_{r['tag'].split('@')[-1]}.json"
            json.dump(r, open(p, "w"), indent=2)
            print(f"导出等花费上限 {p}")


if __name__ == "__main__":
    main()

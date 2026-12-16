# -*- coding: utf-8 -*-
"""
第 2 步决定性一枪：GT 辅助搜索（按 GPT-2026-11-18 方案 1 实现）。

GT 效用定义（GPT 原文）：
    n[s,g,b] = 源 s 在 GT 框 g 内、落在块 b 的点数
    N[s,g]   = sum_b n[s,g,b]
    r[s,g]   = 选中块内的框内点数 / N[s,g]，当 N[s,g] >= 5，否则 0
    F(S)     = sum_g max_{远端源 s} r[s,g]

  整源候选 = 打开该源所有块 → 对它能看到的目标 r=1
  逐块候选 = 只打开自身；跨源取 max，同一目标最多贡献 1

两种策略共用同一 F、同一预算（等花费：整源那趟每帧实际格数）：
  gtsrc   枚举能装下的整源组合，取 F 最大
  gtblk   贪心：每步选 [F(S∪{b}) − F(S)] / 块字节 最大的块

只在最后对选出的掩码跑一次检测，所以每策略只有一次前向。

用法（WSL）：
  python airv2x_gt_search.py <model_dir> --strategy gtsrc --budget whole_cells_0.3.json
  python airv2x_gt_search.py <model_dir> --strategy gtblk --budget whole_cells_0.3.json --blk 12
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import argparse
import itertools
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


PTS_BUF = [None]     # 按源类型分开的逐源点云列表


def _det_getitem(self, idx):
    np.random.seed(SEED_BASE + int(idx))
    out = _orig_getitem(self, idx)
    try:
        ego = out.get("ego", out)
        per = []
        # 掩码行顺序 = ego + 车 + 路侧 + 无人机（与 collaborators 顺序一致）
        for key in ("original_lidar_vis_veh_list", "original_lidar_vis_rsu_list",
                    "original_lidar_vis_drone_list"):
            v = ego.get(key)
            if isinstance(v, list):
                per.extend(v)
        if per:
            PTS_BUF[0] = per
    except Exception:
        pass
    return out


_IFD.__getitem__ = _det_getitem

BLK = 12
STRATEGY = "gtblk"
BUDGET = []
FRAME_I = 0
REC = []
MIN_PTS = 5


def block_grid(H, W, b):
    out = []
    for r0 in range(0, H, b):
        for c0 in range(0, W, b):
            out.append((r0, min(r0 + b, H), c0, min(c0 + b, W)))
    return out


def compute_nsgb(ego, masks_shape, roi, H, Wd, blocks):
    """返回 n[s,g,b]（用 dict: (s,g,b) -> 点数）与 N[s,g]。"""
    lidars = PTS_BUF[0]                # 逐源点云列表（ego 系、已裁剪），索引 0 = ego
    bbx = ego.get("object_bbx_center")
    bmask = ego.get("object_bbx_mask")
    if lidars is None or bbx is None:
        return None, None
    G = np.asarray(bbx).reshape(-1, 7)
    M = np.asarray(bmask).reshape(-1)
    Gv = G[M == 1]
    if len(Gv) == 0:
        return {}, {}
    # origin_lidar: (L, N, 4) 或 list
    L = masks_shape[0]
    x0, y0 = roi[0], roi[1]
    sx = Wd / (roi[3] - roi[0])
    sy = H / (roi[4] - roi[1])
    n_sgb, N_sg = {}, {}
    # 掩码行 s ↔ 逐源点云 lidars[s]（含 ego 在第 0 行；shuffle_ego 把 ego 移到最前，
    # 循环按该顺序 append，所以 veh_list[0] 就是 ego）
    for s in range(1, L):
        pts = lidars[s] if s < len(lidars) else None
        if pts is None:
            continue
        P = np.asarray(pts)
        if P.ndim != 2 or P.shape[0] == 0:
            continue
        xy = P[:, :2]
        for g in range(len(Gv)):
            cx, cy, cz, h, w, ln, yaw = Gv[g][:7]
            # BEV 有向框内判定
            dx = xy[:, 0] - cx
            dy = xy[:, 1] - cy
            ca, sa = np.cos(-yaw), np.sin(-yaw)
            lx = dx * ca - dy * sa
            ly = dx * sa + dy * ca
            inside = (np.abs(lx) <= ln / 2) & (np.abs(ly) <= w / 2)
            if not inside.any():
                continue
            col = ((xy[inside, 0] - x0) * sx).astype(int)
            row = ((xy[inside, 1] - y0) * sy).astype(int)
            ok = (col >= 0) & (col < Wd) & (row >= 0) & (row < H)
            if not ok.any():
                continue
            col, row = col[ok], row[ok]
            for bi, (r0, r1, c0, c1) in enumerate(blocks):
                m2 = (row >= r0) & (row < r1) & (col >= c0) & (col < c1)
                k = int(m2.sum())
                if k:
                    key = (s, g, bi)
                    n_sgb[key] = n_sgb.get(key, 0) + k
                    N_sg[(s, g)] = N_sg.get((s, g), 0) + k
    return n_sgb, N_sg


def score_F(sel_blocks, n_sgb, N_sg, n_gt):
    """sel_blocks: set of (s,b)。返回 F。"""
    if not sel_blocks:
        return 0.0
    per = {}
    for (s, g, bi) in n_sgb:
        if (s, bi) in sel_blocks:
            per[(s, g)] = per.get((s, g), 0) + n_sgb[(s, g, bi)]
    F = 0.0
    for g in range(n_gt):
        best = 0.0
        for (s, gg), tot in per.items():
            if gg != g:
                continue
            Ng = N_sg.get((s, g), 0)
            if Ng >= MIN_PTS:
                best = max(best, tot / Ng)
        F += min(best, 1.0)
    return F


def pick(ego, masks, blocks, cap):
    """返回新掩码 + 记账。"""
    L, _, H, Wd = masks.shape
    out = torch.zeros_like(masks)
    out[0] = 1.0
    if L <= 1 or cap <= 0:
        return out, {"remote_cells": 0, "n_src": 0, "n_blk": 0, "F": 0.0}

    roi = [float(x) for x in ego["_roi"]] if "_roi" in ego else None
    n_sgb, N_sg = compute_nsgb(ego, masks.shape, roi, H, Wd, blocks)
    if n_sgb is None:
        return out, {"remote_cells": 0, "n_src": 0, "n_blk": 0, "F": 0.0}
    G = np.asarray(ego["object_bbx_center"]).reshape(-1, 7)
    M = np.asarray(ego["object_bbx_mask"]).reshape(-1)
    n_gt = int(M.sum())
    sizes = [(r1 - r0) * (c1 - c0) for (r0, r1, c0, c1) in blocks]

    if STRATEGY == "gtsrc":
        best, bestF = [], -1.0
        cand = list(range(1, L))
        full = H * Wd
        for k in range(0, len(cand) + 1):
            if k * full > cap:
                break
            for combo in itertools.combinations(cand, k):
                sel = set()
                for s in combo:
                    for bi in range(len(blocks)):
                        sel.add((s, bi))
                f = score_F(sel, n_sgb, N_sg, n_gt)
                if f > bestF:
                    bestF, best = f, list(combo)
        for s in best:
            out[s] = 1.0
        return out, {"remote_cells": len(best) * full, "n_src": len(best),
                     "n_blk": len(best) * len(blocks), "F": bestF}

    # gtblk 贪心（增量式：只维护每个目标当前的最佳保留比例，避免每步重算整张 F）
    # cur[g] = 当前 max_s r[s,g]；gain(b) 只影响 b 涉及的目标
    g_of = {}          # (s,g) -> 该源该目标的框内总点数
    for (ss, gg), tot in N_sg.items():
        g_of[(ss, gg)] = tot
    cur = [0.0] * n_gt
    # 每个块对每个目标的贡献点数
    blk_contrib = {}
    for (ss, gg, bi), k in n_sgb.items():
        blk_contrib.setdefault((ss, bi), {}).setdefault(gg, 0)
        blk_contrib[(ss, bi)][gg] += k
    # 每个源每个目标已选中的点数
    acc = {}
    sel, used = set(), 0
    curF = 0.0

    def block_gain(s, bi):
        """返回 (ΔF, 新cur字典)，只算这个块涉及的目标。"""
        contrib = blk_contrib.get((s, bi), {})
        dF = 0.0
        updates = {}
        for g, k in contrib.items():
            Ng = g_of.get((s, g), 0)
            if Ng < MIN_PTS:
                continue
            newpts = acc.get((s, g), 0) + k
            newr = min(newpts / Ng, 1.0)
            if newr > cur[g]:
                dF += newr - cur[g]
                updates[g] = (newr, newpts)
        return dF, updates

    while True:
        best_gain, best_key, best_upd = 0.0, None, None
        for s in range(1, L):
            for bi in range(len(blocks)):
                if (s, bi) in sel:
                    continue
                if used + sizes[bi] > cap:
                    continue
                dF, upd = block_gain(s, bi)
                if dF <= 0:
                    continue
                score = dF / sizes[bi]
                if score > best_gain:
                    best_gain, best_key, best_upd = score, (s, bi), upd
        if best_key is None:
            break
        s, bi = best_key
        sel.add(best_key)
        used += sizes[bi]
        for g, (r, pts) in best_upd.items():
            curF += r - cur[g]
            cur[g] = r
            acc[(s, g)] = pts
    for (s, bi) in sel:
        r0, r1, c0, c1 = blocks[bi]
        out[s, :, r0:r1, c0:c1] = 1.0
    return out, {"remote_cells": used, "n_src": -1, "n_blk": len(sel), "F": curF}


def install_hook(roi):
    _orig = W.Communication.forward

    def patched(self, batch_confidence_maps, B):
        masks, rates = _orig(self, batch_confidence_maps, B)
        with torch.no_grad():
            L, _, H, Wd = masks.shape
            blocks = block_grid(H, Wd, BLK)
            cap = BUDGET[min(FRAME_I, len(BUDGET) - 1)] if BUDGET else 0
            ego = HOOK_EGO[0]
            if ego is not None:
                ego["_roi"] = roi
            new, info = pick(ego, masks, blocks, int(cap))
            REC.append(info)
        return new, rates

    W.Communication.forward = patched


HOOK_EGO = [None]


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--strategy", default="gtblk", choices=["gtsrc", "gtblk"])
    ap.add_argument("--budget", required=True)
    ap.add_argument("--blk", type=int, default=12)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/gt_search.json")
    args = ap.parse_args()

    global BLK, STRATEGY, BUDGET, REC, FRAME_I
    BLK, STRATEGY = int(args.blk), args.strategy
    bj = json.load(open(args.budget))
    BUDGET = bj["cells_per_frame_list"]

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
    roi = hypes["postprocess"]["anchor_args"]["cav_lidar_range"]
    ch = int(hypes["model"]["args"]["where2com_fusion"]["num_filters"][0])

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_hook(roi)

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)
    thrs = [0.3, 0.5, 0.7]
    rec = {t: [] for t in thrs}
    n_gt = 0
    for i, batch in enumerate(dl):
        if args.frames and i >= args.frames:
            break
        FRAME_I = i
        HOOK_EGO[0] = batch["ego"]
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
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
        M2 = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b2 in range(len(G)):
                M2[a, b2] = float(common_utils.compute_iou(dp[a], [gp[b2]])[0])
        order = np.argsort(-S)
        for t in thrs:
            used = set()
            for a in order:
                b2 = int(np.argmax(M2[a]))
                if M2[a, b2] >= t and b2 not in used:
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

    cells = float(np.mean([x["remote_cells"] for x in REC])) if REC else 0
    Fs = [x["F"] for x in REC]
    row = {
        "tag": f"{STRATEGY}@blk{BLK}", "strategy": STRATEGY, "blk": BLK,
        "ap@0.3": aps[0.3], "ap@0.5": aps[0.5], "ap@0.7": aps[0.7],
        "cells_per_frame": cells, "bytes_per_frame": cells * ch * 4,
        "n_src": float(np.mean([x["n_src"] for x in REC])) if REC else 0,
        "n_blk": float(np.mean([x["n_blk"] for x in REC])) if REC else 0,
        "F_mean": float(np.mean(Fs)) if Fs else 0.0,
        "F_list": [round(x, 3) for x in Fs],
        "n_gt": n_gt,
    }
    print(f"[{row['tag']}] AP@0.5 {row['ap@0.5']:.4f}  @0.3 {row['ap@0.3']:.4f}  "
          f"@0.7 {row['ap@0.7']:.4f}  格/帧 {cells:.0f}  F均值 {row['F_mean']:.2f}  "
          f"源 {row['n_src']:.1f}  块 {row['n_blk']:.0f}", flush=True)
    print(f"  逐帧 F: {row['F_list']}", flush=True)

    old = []
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
        except Exception:
            old = []
    json.dump(old + [row], open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"已写 {args.out}")


if __name__ == "__main__":
    main()

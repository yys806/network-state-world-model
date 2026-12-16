# -*- coding: utf-8 -*-
"""
收益空间筛查 v1（先看有没有空间，不是正式验收）。

依据：GPT-6.2-sol 2026-11-18 第二轮任务书 B1–B6。
  - 计费单位 = 每个块的「自包含包」真实序列化字节：特征 INT8 + zlib，含块索引头
  - 块定义在掩码网格（100×352，0.8 m/格）上，12×12 格 = 9.6 m；对应特征 24×24 格
  - 预登记门槛 delta_min = 0.010（绝对 BEV AP@0.5），敏感性 0.005 / 0.020
  - 预登记编码损伤门槛 epsilon_codec = 0.005
  - 预算三档 beta ∈ {0.03, 0.10, 0.30}，分母 F_ref = 该帧全传的独立块字节总和

策略（都用同一批候选包、同一服务约束、同一检测器）：
  ego        零远端包（下界）
  full       全传（不按预算，参考）
  conf_blk   按置信度选块
  conf_byte  按「置信度/块字节」选块
  rand_blk   随机选块（多个种子）
  gt_blk     GT 辅助选块（特权诊断，不是上界）

用法（WSL）：
  .venv/bin/python code/scripts/airv2x_byte_sweep.py <model_dir> \
      --frames 6 --budgets 0.03,0.10,0.30 --seeds 3 \
      --out code/artifacts/byte_sweep.json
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

# ---------------- 全局状态 ----------------
BLK = 12            # 掩码网格上的块边长
STRATEGY = "full"
BUDGET_BYTES = 0
RNG = np.random.RandomState(0)
FRAME_I = 0
HDR_BYTES = 8       # 块头：源 ID + 块行列索引 + 有效尺寸，保守取 8 B

CAP = {}            # 当前帧捕获
REC = []            # 当前策略记账
EGO_REF = [None]


def q_int8(t):
    a = t.float()
    amax = float(a.abs().max())
    if amax <= 0:
        return a.clone().to(torch.int8)
    scale = amax / 127.0
    return torch.clamp(torch.round(a / scale), -127, 127).to(torch.int8)


def block_bytes(patch):
    """一个自包含块包的真实字节：INT8 + zlib + 头。"""
    q = q_int8(patch)
    return len(zlib.compress(q.numpy().tobytes(), 6)) + HDR_BYTES


def mask_blocks(H, W, b):
    out = []
    for r0 in range(0, H, b):
        for c0 in range(0, W, b):
            out.append((r0, min(r0 + b, H), c0, min(c0 + b, W)))
    return out


def compute_block_costs(feat, blocks):
    """feat: (L, C, 2H, 2W)；块在掩码网格，对应特征 2×。返回 {(s,bi): bytes}。"""
    costs = {}
    for s in range(feat.shape[0]):
        for bi, (r0, r1, c0, c1) in enumerate(blocks):
            patch = feat[s, :, 2 * r0:2 * r1, 2 * c0:2 * c1].contiguous()
            costs[(s, bi)] = block_bytes(patch)
    return costs


def compute_gt_contrib(lidars, masks_shape, roi, H, Wd, blocks, gt_boxes):
    """每块对每个 GT 的框内点数贡献（沿用 gt_search 的 F 定义）。"""
    x0, y0 = roi[0], roi[1]
    sx = Wd / (roi[3] - roi[0])
    sy = H / (roi[4] - roi[1])
    n_sgb, N_sg = {}, {}
    L = masks_shape[0]
    for s in range(1, L):
        pts = lidars[s] if s < len(lidars) else None
        if pts is None:
            continue
        P = np.asarray(pts)
        if P.ndim != 2 or P.shape[0] == 0:
            continue
        xy = P[:, :2]
        for g in range(len(gt_boxes)):
            cx, cy, cz, h, w, ln, yaw = gt_boxes[g][:7]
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
                    n_sgb[(s, g, bi)] = n_sgb.get((s, g, bi), 0) + k
                    N_sg[(s, g)] = N_sg.get((s, g), 0) + k
    return n_sgb, N_sg


def select(blocks, costs, conf_vals, L, budget, strategy, n_gt, gt_pack):
    """返回选中的 (s, bi) 集合与记账。"""
    sel = []
    if strategy == "ego":
        return sel, {"bytes": 0}
    if strategy == "full":
        for s in range(1, L):
            for bi in range(len(blocks)):
                sel.append((s, bi))
        return sel, {"bytes": int(sum(costs.values()))}

    cand = []
    if strategy in ("conf_blk", "conf_byte"):
        for s in range(1, L):
            for bi in range(len(blocks)):
                c = conf_vals[s][bi]
                if c <= 0:
                    continue
                cb = max(costs[(s, bi)], 1)
                key = c / cb if strategy == "conf_byte" else c
                cand.append((key, s, bi))
    elif strategy == "rand_blk":
        for s in range(1, L):
            for bi in range(len(blocks)):
                cand.append((RNG.rand(), s, bi))
    elif strategy == "gt_fill":
        n_sgb, N_sg = gt_pack
        per_blk = {}
        for (ss, gg, bi), k in n_sgb.items():
            per_blk[(ss, bi)] = per_blk.get((ss, bi), 0) + k
        cand2 = [(k / max(costs[(s, bi)], 1), s, bi) for (s, bi), k in per_blk.items()]
        cand2.sort(key=lambda x: -x[0])
        used = 0
        for _, s, bi in cand2:
            if used + costs[(s, bi)] > budget:
                continue
            used += costs[(s, bi)]
            sel.append((s, bi))
        return sel, {"bytes": int(used)}

    elif strategy == "gt_blk":
        n_sgb, N_sg = gt_pack
        MIN_PTS = 5
        cur = [0.0] * n_gt
        acc = {}
        blk_contrib = {}
        for (ss, gg, bi), k in n_sgb.items():
            blk_contrib.setdefault((ss, bi), {})[gg] = k
        # 贪心：每步选 边际F/字节 最大的块
        used = 0
        remaining = {(s, bi) for s in range(1, L) for bi in range(len(blocks))}
        while True:
            best = None
            for (s, bi) in remaining:
                if used + costs[(s, bi)] > budget:
                    continue
                contrib = blk_contrib.get((s, bi), {})
                dF = 0.0
                for g, k in contrib.items():
                    Ng = N_sg.get((s, g), 0)
                    if Ng < MIN_PTS:
                        continue
                    newr = min((acc.get((s, g), 0) + k) / Ng, 1.0)
                    if newr > cur[g]:
                        dF += newr - cur[g]
                if dF <= 0:
                    continue
                sc = dF / max(costs[(s, bi)], 1)
                if best is None or sc > best[0]:
                    best = (sc, s, bi, contrib)
            if best is None:
                break
            _, s, bi, contrib = best
            sel.append((s, bi))
            remaining.discard((s, bi))
            used += costs[(s, bi)]
            for g, k in contrib.items():
                Ng = N_sg.get((s, g), 0)
                if Ng < MIN_PTS:
                    continue
                newr = min((acc.get((s, g), 0) + k) / Ng, 1.0)
                if newr > cur[g]:
                    cur[g] = newr
                    acc[(s, g)] = acc.get((s, g), 0) + k
        return sel, {"bytes": int(used)}

    cand.sort(key=lambda x: -x[0])
    used = 0
    for _, s, bi in cand:
        if used + costs[(s, bi)] > budget:
            continue
        used += costs[(s, bi)]
        sel.append((s, bi))
    return sel, {"bytes": int(used)}


def install_hook():
    _comm_orig = W.Communication.forward

    def comm_patched(self, batch_confidence_maps, B):
        masks, rates = _comm_orig(self, batch_confidence_maps, B)
        with torch.no_grad():
            L, _, H, Wd = masks.shape
            blocks = mask_blocks(H, Wd, BLK)
            conf = batch_confidence_maps[0].sigmoid().max(dim=1)[0].numpy()  # (L,H,W)
            feat = CAP.get("x")           # (L, C, 2H, 2W)
            if feat is None:
                return masks, rates
            if "costs" not in CAP:
                CAP["costs"] = compute_block_costs(feat, blocks)
                _v = list(CAP["costs"].values())
                print(f"[dbg] feat={tuple(feat.shape)} blocks={len(blocks)} "
                      f"costs_n={len(_v)} sum={sum(_v)} min={min(_v)} max={max(_v)}", flush=True)
            costs = CAP["costs"]
            conf_vals = []
            for s in range(L):
                row = []
                for (r0, r1, c0, c1) in blocks:
                    row.append(float(conf[s, r0:r1, c0:c1].sum()))
                conf_vals.append(row)
            n_gt = int(np.asarray(CAP["gt_mask"]).reshape(-1).sum())
            out = torch.zeros_like(masks)
            out[0] = 1.0
            sel, info = select(blocks, costs, conf_vals, L, BUDGET_BYTES,
                               STRATEGY, n_gt, CAP.get("gt_pack"))
            for (s, bi) in sel:
                r0, r1, c0, c1 = blocks[bi]
                out[s, :, r0:r1, c0:c1] = 1.0
            REC.append({**info, "n_blk": len(sel)})
        return out, rates

    W.Communication.forward = comm_patched

    _fuse_orig = W.Where2comm.forward

    def fuse_patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
        CAP["x"] = x.detach()
        return _fuse_orig(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    W.Where2comm.forward = fuse_patched


PTS_BUF = [None]
PTS_ALL = []        # 逐帧点云列表，预加载时按顺序累积


def patch_getitem():
    _g = _IFD.__getitem__

    def _gi(self, idx):
        out = _g(self, idx)
        try:
            ego = out.get("ego", out)
            per = []
            for key in ("original_lidar_vis_veh_list", "original_lidar_vis_rsu_list",
                        "original_lidar_vis_drone_list"):
                v = ego.get(key)
                if isinstance(v, list):
                    per.extend(v)
            if per:
                PTS_BUF[0] = per
                PTS_ALL.append(per)
        except Exception:
            pass
        return out

    _IFD.__getitem__ = _gi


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
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--budgets", default="0.03,0.10,0.30")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--blk", type=int, default=12)
    ap.add_argument("--out", default="/mnt/d/shen/PKU/PIJWM/code/artifacts/byte_sweep.json")
    ap.add_argument("--only", default="", help="只跑这些策略，逗号分隔；空=全部")
    args = ap.parse_args()

    global BLK
    BLK = args.blk
    budgets = [float(x) for x in args.budgets.split(",")]

    with open(os.path.join(args.model_dir, "config.yaml"), encoding="utf-8") as f:
        hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
    roi = hypes["postprocess"]["anchor_args"]["cav_lidar_range"]

    ds = build_dataset(hypes, visualize=False, train=False)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model, 16)
    model.eval()
    install_hook()
    patch_getitem()

    dl = DataLoader(ds, batch_size=1, num_workers=0,
                    collate_fn=ds.collate_batch_test, shuffle=False)

    # 先把 6 帧的 batch 缓存下来（避免重复读盘）
    batches = []
    for i, b in enumerate(dl):
        if args.frames and i >= args.frames:
            break
        batches.append(b)

    results = []

    def run_one(batch, strategy, budget, seed):
        global STRATEGY, BUDGET_BYTES, RNG, CAP, REC
        STRATEGY, BUDGET_BYTES = strategy, int(budget)
        RNG = np.random.RandomState(seed)
        _bm = np.asarray(batch["ego"]["object_bbx_mask"]).reshape(-1)
        _bc = np.asarray(batch["ego"]["object_bbx_center"]).reshape(-1, 7)
        CAP = {"gt_mask": _bm, "gt_boxes": _bc[_bm == 1]}
        if strategy in ("gt_blk", "gt_fill"):
            blocks = mask_blocks(100, 352, BLK)
            print(f"[dbg-gt] lidars={len(PTS_BUF[0]) if PTS_BUF[0] else 0} "
                  f"boxes={len(CAP['gt_boxes'])}", flush=True)
            CAP["gt_pack"] = compute_gt_contrib(
                PTS_BUF[0] or [], (len(PTS_BUF[0]) if PTS_BUF[0] else 11, 1, 100, 352),
                roi, 100, 352, blocks, CAP["gt_boxes"])
        REC = []
        t0 = time.time()
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        dt = time.time() - t0
        pb, ps, _pl, gb = out[0], out[1], out[2], out[3]
        if gb is None or pb is None or len(pb) == 0:
            return None
        G = common_utils.torch_tensor_to_numpy(gb)
        P = common_utils.torch_tensor_to_numpy(pb)
        S = common_utils.torch_tensor_to_numpy(ps)
        dp = list(common_utils.convert_format(P))
        gp = list(common_utils.convert_format(G))
        M2 = np.zeros((len(P), len(G)))
        for a in range(len(P)):
            for b2 in range(len(G)):
                M2[a, b2] = float(common_utils.compute_iou(dp[a], [gp[b2]])[0])
        order = np.argsort(-S)
        aps = {}
        for t in (0.3, 0.5, 0.7):
            used, rec = set(), []
            for a in order:
                b2 = int(np.argmax(M2[a]))
                if M2[a, b2] >= t and b2 not in used:
                    used.add(b2)
                    rec.append((float(S[a]), 1))
                else:
                    rec.append((float(S[a]), 0))
            r = sorted(rec, key=lambda x: -x[0])
            tp = np.cumsum([x[1] for x in r])
            fp = np.cumsum([1 - x[1] for x in r])
            aps[t] = voc_ap(tp / max(len(G), 1), tp / np.maximum(tp + fp, 1e-9))
        bytes_sent = int(sum(x.get("bytes", 0) for x in REC)) if REC else 0
        n_blk = int(sum(x.get("n_blk", 0) for x in REC)) if REC else 0
        return {"ap": aps, "bytes": bytes_sent, "n_blk": n_blk, "seconds": round(dt, 1)}

    # 先跑全传，拿到 F_ref
    for fi, batch in enumerate(batches):
        if fi < len(PTS_ALL):
            PTS_BUF[0] = PTS_ALL[fi]
        full = run_one(batch, "full", 0, 0)
        f_ref = full["bytes"] if full else 0
        row = {"frame": fi, "f_ref_bytes": f_ref, "full": full}
        print(f"[frame {fi}] F_ref = {f_ref} bytes", flush=True)
        only = [x.strip() for x in args.only.split(",") if x.strip()]
        def want(name):
            return (not only) or any(name.startswith(o) for o in only)
        if want("ego"):
            row["ego"] = run_one(batch, "ego", 0, 0)
        for beta in budgets:
            bud = int(beta * f_ref)
            for st in ("conf_blk", "conf_byte", "gt_blk", "gt_fill"):
                if want(st):
                    row[f"{st}@{beta}"] = run_one(batch, st, bud, 0)
            if want("rand_blk"):
                for sd in range(args.seeds):
                    row[f"rand_blk@{beta}_s{sd}"] = run_one(batch, "rand_blk", bud, 1000 + sd)
        results.append(row)
        _line = {k: (round(v["ap"][0.5], 4) if isinstance(v, dict) and "ap" in v else None)
                 for k, v in row.items() if isinstance(v, dict)}
        print(f"[frame {fi}] " + json.dumps(_line, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"args": vars(args), "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("DONE", args.out)


if __name__ == "__main__":
    main()

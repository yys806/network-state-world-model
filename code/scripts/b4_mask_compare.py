# -*- coding: utf-8 -*-
"""0.9.5 三种「未收到」掩码规则的 AP 对比（诊断量）。

同一到达集下比较：
  A 不掩码      —— 补零块照常参与注意力（= B3/B4 现状）
  B1 源级 any   —— 该源只要到 1 块，整源判为有效
  B2 源级 maj   —— 该源到达字节 >= 50% 才判为有效
  C token 级    —— 按锚点归属逐位置判定（0.9.4 实现）

GPT 口径：AP 差只作诊断量，不以 AP 上涨为验收项。
硬验收：V1 三/四组到达集完全一致；V2 全传 p=1.00 时四组 AP 相同。

环境变量：NFRAMES（默认 12）、TIERS_CSV（默认 0.25,0.50）、SEL_SEED、OUT_PATH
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
import torch.nn.functional as F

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
from opencood.models.where2comm_modules.where2comm_fuse import (  # noqa: E402
    ScaledDotProductAttention, AttentionFusion,
)
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

from b3_core import build_ledger, reconstruct  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

install()

# ---- post_process 7→6 补丁（与 b3_sweep_v3 相同）----
_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "12"))
TIERS = ([float(x) for x in os.environ["TIERS_CSV"].split(",")]
         if os.environ.get("TIERS_CSV") else [0.25, 0.50])
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.environ.get("OUT_PATH") or os.path.join(ART, "b4_mask_compare.json")

GROUPS = ["A_nomask", "B1_src_any", "B2_src_majority", "C_token"]

CUR = {"rows": None, "capture": False, "x": None, "avail_by_hw": None}
_fuse = W.Where2comm.forward
_orig_sdpa = ScaledDotProductAttention.forward
_orig_af = AttentionFusion.forward


def _sdpa_patched(self, query, key, value):
    score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim
    av = CUR.get("avail_by_hw")
    if av:
        # _af_patched 已把 avail_by_hw 收窄成只剩当前尺度，取唯一一项
        (a,) = av.values()
        m = a.permute(1, 2, 0).reshape(-1, 1, a.shape[0])
        score = score.masked_fill(~m, float("-inf"))
    return torch.bmm(F.softmax(score, -1), value)


def _af_patched(self, x, avail=None):
    cav_num, C, H, W = x.shape
    x = x.view(cav_num, C, -1).permute(2, 0, 1)
    # 尺寸检查：avail 必须与该层 H,W 对应
    av = CUR.get("avail_by_hw")
    keep = None
    if av:
        if (H, W) not in av:
            raise RuntimeError(f"缺少尺度 {H}x{W} 的 avail；已有 {list(av)}")
        a = av[(H, W)]
        if a.shape[0] != cav_num:
            raise RuntimeError(f"avail 源数 {a.shape[0]} != cav_num {cav_num}")
        keep = CUR["avail_by_hw"]
        CUR["avail_by_hw"] = {(H, W): a}
    ctx = self.att(x, x, x)
    if keep is not None:
        CUR["avail_by_hw"] = keep
    return ctx.permute(1, 2, 0).view(cav_num, C, H, W)[0]


ScaledDotProductAttention.forward = _sdpa_patched
AttentionFusion.forward = _af_patched


def _fuse_patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    if CUR["rows"] is None:
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    xr = reconstruct(x, CUR["rows"], sent_only=True)
    return _fuse(self, xr, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _fuse_patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)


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


def attach_l2(rows, X):
    for r in rows:
        s, r0, c0 = r["src_idx"], r["blk_r0"], r["blk_c0"]
        hh, ww = r["blk_hh"], r["blk_ww"]
        r["l2"] = float(np.linalg.norm(X[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float64)))


def pick_l2(rows, budget):
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    cand.sort(key=lambda r: (-r["l2"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    used = 0
    for r in cand:
        if used + r["billed_bytes"] <= budget:
            r["sent"] = 1
            r["arrived"] = 1
            used += r["billed_bytes"]
    return used


def build_avail_source_level(rows, n_src, H, W, criterion):
    """整源二元：any / majority。返回 (L,H,W) bool tensor。"""
    a = torch.zeros(n_src, H, W, dtype=torch.bool)
    per = {}
    for r in rows:
        e = per.setdefault(r["src_idx"], {"sent": 0, "total": 0, "ego": r["is_ego"]})
        if r["is_empty"] == 0:
            e["total"] += 1
            if r["sent"] == 1:
                e["sent"] += 1
    for s, e in per.items():
        if e["ego"]:
            a[s] = True
            continue
        if e["total"] == 0:
            a[s] = True          # 空源无内容可丢，视作有效
            continue
        ratio = e["sent"] / e["total"]
        ok = (e["sent"] >= 1) if criterion == "any" else (ratio >= 0.5)
        if ok:
            a[s] = True
    return a


def build_avail_token(rows, n_src, H, W, stride):
    """锚点规则：token (r,c) 锚点在输入 (r*stride, c*stride)，继承所在块 arrived。"""
    a = torch.zeros(n_src, H, W, dtype=torch.bool)
    by = {}
    for r in rows:
        by.setdefault(r["src_idx"], []).append(
            (r["blk_r0"], r["blk_c0"], r["blk_hh"], r["blk_ww"],
             int(r["arrived"]), int(r["is_empty"]), int(r["is_ego"])))
    for s in range(n_src):
        blks = by.get(s, [])
        is_ego = any(b[6] for b in blks)
        if is_ego:
            a[s] = True
            continue
        for rr in range(H):
            ar = rr * stride
            for cc in range(W):
                ac = cc * stride
                for (r0, c0, hh, ww, arr, emp, _e) in blks:
                    if r0 <= ar < r0 + hh and c0 <= ac < c0 + ww:
                        if arr == 1 or emp == 1:
                            a[s, rr, cc] = True
                        break
    return a


SCALES = [(100, 352, 2), (50, 176, 4), (25, 88, 8)]

STAT = {f"{p:.2f}": {g: {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
                     for g in GROUPS} for p in TIERS}
TOT = {f"{p:.2f}": {g: {"budget": 0, "used": 0, "sent": 0, "frames": 0,
                        "sent_ids": set()} for g in GROUPS} for p in TIERS}

for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    CUR["capture"] = True
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    CUR["capture"] = False
    x = CUR["x"]
    N = x.shape[0]
    meta = meta_from_batch(batch, N)
    base_rows, full_bytes, n_nonempty = build_ledger(x, meta, f"val|{i:03d}", seed=SEL_SEED)
    attach_l2(base_rows, x)

    for tier in TIERS:
        key = f"{tier:.2f}"
        budget = int(np.floor(tier * full_bytes)) if tier < 1.0 else 10**12
        rows = [dict(r) for r in base_rows]
        used = pick_l2(rows, budget)

        # 到达块 ID 集合（V1 证据）
        ids = {(r["src_idx"], r["blk_r0"], r["blk_c0"]) for r in rows if r["sent"] == 1}

        for g in GROUPS:
            if g == "A_nomask":
                CUR["avail_by_hw"] = None
            elif g in ("B1_src_any", "B2_src_majority"):
                crit = "any" if g == "B1_src_any" else "majority"
                av = {}
                for (H, W, st) in SCALES:
                    av[(H, W)] = build_avail_source_level(rows, N, H, W, crit)
                CUR["avail_by_hw"] = av
            else:
                av = {}
                for (H, W, st) in SCALES:
                    av[(H, W)] = build_avail_token(rows, N, H, W, st)
                CUR["avail_by_hw"] = av

            CUR["rows"] = rows
            with torch.no_grad():
                out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
            CUR["rows"] = None
            CUR["avail_by_hw"] = None

            pb, ps, pl, gb, gcl, _ = out
            st = STAT[key][g]
            if gb is not None and len(gb) > 0:
                if pb is None or len(pb) == 0:
                    for t in THRS:
                        st[t]["gt"] += len(gb)
                else:
                    for t in THRS:
                        EV.caluclate_tp_fp(pb, ps, gb, st, t)

            TOT[key][g]["budget"] += budget if tier < 1.0 else full_bytes
            TOT[key][g]["used"] += used
            TOT[key][g]["sent"] += sum(r["sent"] for r in rows)
            TOT[key][g]["frames"] += 1
            TOT[key][g]["sent_ids"] |= ids

    print(f"帧{i}: N={N} 非空{n_nonempty} full={full_bytes:,}B  [{i+1}/{NFRAMES}]", flush=True)

results = {}
print("\n=== 结果（AP@0.5，诊断量）===", flush=True)
print(f"{'档位':>6} {'组':>16} {'AP@0.3':>8} {'AP@0.5':>8} {'AP@0.7':>8} {'利用率':>8}", flush=True)
print("-" * 66, flush=True)
for p in TIERS:
    key = f"{p:.2f}"
    for g in GROUPS:
        aps = {}
        for t in THRS:
            ap, _, _ = EV.calculate_ap(STAT[key][g], t, False)
            aps[f"ap@{t:.1f}"] = round(float(ap), 6)
        tot = TOT[key][g]
        util = round(tot["used"] / tot["budget"], 4) if tot["budget"] > 0 else None
        results.setdefault(key, {})[g] = {
            **aps, "utilization": util, "sent_blocks": int(tot["sent"]),
            "frames": tot["frames"], "n_sent_ids": len(tot["sent_ids"])}
        print(f"{p:>6.2f} {g:>16} {aps['ap@0.3']:>8.4f} {aps['ap@0.5']:>8.4f} "
              f"{aps['ap@0.7']:>8.4f} {(util or 0):>8.4f}", flush=True)

# V1：同档内四组到达块 ID 集合必须完全相同
v1 = {}
for key in results:
    sets = [TOT[key][g]["sent_ids"] for g in GROUPS]
    same = all(s == sets[0] for s in sets)
    v1[key] = {"same_arrival_set": bool(same), "n_ids": len(sets[0])}
print("\n=== V1 到达集一致性 ===", flush=True)
for k, v in v1.items():
    print(f"  {k}: 四组块ID集合相同={v['same_arrival_set']} ({v['n_ids']} 块)", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"results": results, "V1": v1, "n_frames": NFRAMES,
               "sel_seed": SEL_SEED, "tiers": TIERS, "groups": GROUPS,
               "strategy": "l2_global",
               "note": "AP 仅作诊断量；同一到达集，唯一变量是掩码规则",
               "scales": SCALES}, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}", flush=True)

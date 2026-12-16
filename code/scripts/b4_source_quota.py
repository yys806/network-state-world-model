# -*- coding: utf-8 -*-
"""0.9.2 L2 消融：固定每源字节配额，分开「选块」与「选源」。

四组对照（B 为该帧非 ego 全传计费字节）：
  g1 全局 L2       ：全帧按 L2 降序贪心（复现 B4 的 l2，作基准）
  g2 每源配额+L2   ：每源分 B/K，源内按 L2 降序，装不满不回流
  g3 每源配额+随机 ：每源分 B/K，源内按哈希序（与 B4 random 同一机制）
  g4 全局随机      ：全帧按哈希序贪心（复现 B4 的 random）

g2 与 g3 的源间配额完全相同，二者之差即「块级重要性」效应。

判定（跑前写死）：
  g2 - g3 > 0 且 CI 下限 > 0  -> 块级重要性成立
  g2 ≈ g3（差在噪声内）        -> L2 只是选源，B4 结论降级
  中间态                       -> 报差值+CI，不下结论

必报：四组源字节份额（验证 g2/g3 配额确实相同）+ 实际用量（不回流可能浪费预算）。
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
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

from b3_core import BLK, build_ledger, reconstruct  # noqa: E402
from b3_determinism_patch import install  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp
install()

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "48"))
TIERS = [float(x) for x in os.environ.get("TIERS_CSV", "0.25,0.50").split(",")]
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
THRS = [0.30, 0.50, 0.70]
GROUPS = ["g1_global_l2", "g2_quota_l2", "g3_quota_rand", "g4_global_rand"]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.environ.get("OUT_PATH") or os.path.join(ART, f"b4_source_quota_{SEL_SEED}.json")

CUR = {"rows": None, "capture": False, "x": None}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    if CUR["rows"] is None:
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    xr = reconstruct(x, CUR["rows"], sent_only=True)
    return _fuse(self, xr, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
print(f"ego_type={ego_type} NFRAMES={NFRAMES} SEL_SEED={SEL_SEED} TIERS={TIERS}\n")

STAT = {(g, f"{p:.2f}"): {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
        for g in GROUPS for p in TIERS}
USED = {(g, f"{p:.2f}"): {"used": 0, "budget": 0, "blocks": 0, "by_src": {}}
        for g in GROUPS for p in TIERS}
FRAME_SRC = {}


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
    return rows


def pick_global(rows, budget, key):
    """全帧贪心。key='l2' 或 'rand'。"""
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    if key == "l2":
        cand.sort(key=lambda r: (-r["l2"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    else:
        cand.sort(key=lambda r: (r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    used, n, by = 0, 0, {}
    for r in cand:
        if used + r["billed_bytes"] <= budget:
            r["sent"] = 1
            r["arrived"] = 1
            used += r["billed_bytes"]
            n += 1
            by[r["src_type"]] = by.get(r["src_type"], 0) + r["billed_bytes"]
    return used, n, by


def pick_quota(rows, budget, key):
    """固定每源字节上限：每源分 floor(budget/K)，源内排序，装不满不回流。

    返回 (used, n, by_src, per_src)，per_src = {src_idx: {"cap": int, "used": int}}
    —— GPT 要求记录每帧每源的配额与实装字节，因为相同上限不等于相同实装。
    """
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    srcs = sorted({r["src_idx"] for r in cand})
    K = len(srcs)
    if K == 0:
        return 0, 0, {}, {}
    share = budget // K
    used, n, by, per_src = 0, 0, {}, {}
    for s in srcs:
        mine = [r for r in cand if r["src_idx"] == s]
        if key == "l2":
            mine.sort(key=lambda r: (-r["l2"], r["blk_r0"], r["blk_c0"]))
        else:
            mine.sort(key=lambda r: (r["order_key"], r["blk_r0"], r["blk_c0"]))
        u = 0
        for r in mine:
            if u + r["billed_bytes"] <= share:
                r["sent"] = 1
                r["arrived"] = 1
                u += r["billed_bytes"]
                n += 1
                by[r["src_type"]] = by.get(r["src_type"], 0) + r["billed_bytes"]
        used += u
        per_src[s] = {"cap": int(share), "used": int(u)}
    return used, n, by, per_src


dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

res = {"n_frames": 0, "sel_seed": SEL_SEED, "tiers": {}, "per_frame": [], "frame_src": {}}

for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    frame_id = f"val|{i:03d}"

    CUR["capture"] = True
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    CUR["capture"] = False
    x = CUR["x"]
    N = x.shape[0]

    meta = meta_from_batch(batch, N)
    rows, full_bytes, n_nonempty = build_ledger(x, meta, frame_id, seed=SEL_SEED)
    attach_l2(rows, x)

    line = [f"帧{i:>2} N={N:>2} 非空={n_nonempty:>4} full={full_bytes:,}B"]
    for p in TIERS:
        key = f"{p:.2f}"
        budget = int(np.floor(p * full_bytes))
        for g in GROUPS:
            rr = [dict(r) for r in rows]
            for r in rr:
                r["sent"] = 0
                r["arrived"] = 0
            per_src = {}
            if g == "g1_global_l2":
                used, n_sent, by = pick_global(rr, budget, "l2")
            elif g == "g2_quota_l2":
                used, n_sent, by, per_src = pick_quota(rr, budget, "l2")
            elif g == "g3_quota_rand":
                used, n_sent, by, per_src = pick_quota(rr, budget, "rand")
            else:
                used, n_sent, by = pick_global(rr, budget, "rand")

            CUR["rows"] = rr
            with torch.no_grad():
                out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
            CUR["rows"] = None

            pb, ps_, pl, gb, gcl, _ = out
            st = STAT[(g, key)]
            if gb is not None and len(gb) > 0:
                if pb is None or len(pb) == 0:
                    for t in THRS:
                        st[t]["gt"] += len(gb)
                else:
                    for t in THRS:
                        EV.caluclate_tp_fp(pb, ps_, gb, st, t)

            if per_src:
                FRAME_SRC.setdefault(f"{g}@{key}", []).append(
                    {"frame": frame_id, "per_src": per_src, "used": used, "budget": budget})
            u = USED[(g, key)]
            u["used"] += used
            u["budget"] += budget
            u["blocks"] += n_sent
            for k2, v2 in by.items():
                u["by_src"][k2] = u["by_src"].get(k2, 0) + v2
        line.append(f"{key}:ok")
    print("  ".join(line), flush=True)
    res["per_frame"].append({"frame": frame_id, "N_src": N, "full_bytes": full_bytes})
    res["n_frames"] += 1

print("\n" + "=" * 84)
for p in TIERS:
    key = f"{p:.2f}"
    res["tiers"][key] = {}
    for g in GROUPS:
        aps = {}
        for t in THRS:
            ap, _, _ = EV.calculate_ap(STAT[(g, key)], t, False)
            aps[f"ap@{t:.1f}"] = round(float(ap), 6)
        u = USED[(g, key)]
        tot = sum(u["by_src"].values()) or 1
        share = {k2: round(v2 / tot, 4) for k2, v2 in u["by_src"].items()}
        util = u["used"] / u["budget"] if u["budget"] else 0.0
        res["tiers"][key][g] = {"ap": aps, "used": u["used"], "budget": u["budget"],
                                "util": round(util, 4), "blocks": u["blocks"],
                                "by_src_share": share}
        print(f"{key} {g:>15}: AP@0.5={aps['ap@0.5']:.4f}  AP@0.3={aps['ap@0.3']:.4f}  "
              f"AP@0.7={aps['ap@0.7']:.4f}  利用率={util:.4f}  块={u['blocks']}  份额={share}")

print("\n=== 核心对比 g2(配额+L2) − g3(配额+随机) ===")
for p in TIERS:
    key = f"{p:.2f}"
    a = res["tiers"][key]["g2_quota_l2"]["ap"]["ap@0.5"]
    b = res["tiers"][key]["g3_quota_rand"]["ap"]["ap@0.5"]
    c = res["tiers"][key]["g1_global_l2"]["ap"]["ap@0.5"]
    d = res["tiers"][key]["g4_global_rand"]["ap"]["ap@0.5"]
    print(f"{key}: g2−g3 = {a-b:+.4f}   g1−g2 = {c-a:+.4f}   g4 = {d:.4f}")

res["frame_src"] = FRAME_SRC
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

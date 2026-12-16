# -*- coding: utf-8 -*-
"""PIJWM 1.0.0 Phase A：决策推演与账本（纯规则，秒级，不跑检测）。

按 Gemini 2026-11-22 建议的两阶段解耦：
  Phase A（本文件）：模块 1/6/7/8/9 全走规则，输出 arrived_ids 与四部分记录
  Phase B（pijwm_phaseB.py）：拿 arrived_ids 重建特征 → 跑检测 → AP

每帧只做 1 次推理，仅用于捕获特征张量 x（重建需要它）。
所有调度/账本计算都在 CPU numpy 上，不进神经网络内循环。

实验矩阵（GPT 裁决：扫预算不锁口径）：
  预算 ∈ {45,000 / 90,000 / 180,000 / 360,000} B，另加「不设上限」参考点
  策略 ∈ {blind（哈希序=盲目抢发）, value（L2 降序=价值优先）}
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

from b3_core import build_ledger  # noqa: E402
from b3_determinism_patch import install  # noqa: E402
import pijwm_rules as R  # noqa: E402

install()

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
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
N_GROUPS = int(os.environ.get("N_GROUPS", "12"))
BITS_PER_CELL = int(os.environ.get("BITS_PER_CELL", "15000"))
BUDGETS = [int(x) for x in os.environ.get(
    "BUDGETS", "45000,90000,180000,360000").split(",")]
STRATEGIES = [s for s in os.environ.get(
    "STRATEGIES", "blind,value,density").split(",") if s]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.environ.get("OUT_PATH") or os.path.join(ART, "pijwm_phaseA.json")
REC_DIR = os.path.join(ART, "pijwm_records")

CUR = {"capture": False, "x": None}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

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
        blk = X[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float64)
        r["l2"] = float(np.linalg.norm(blk))


os.makedirs(REC_DIR, exist_ok=True)

summary = {"params": {"n_frames": NFRAMES, "n_groups": N_GROUPS,
                      "bits_per_cell": BITS_PER_CELL, "budgets": BUDGETS,
                      "strategies": STRATEGIES, "sel_seed": SEL_SEED,
                      "slot_ms": R.SLOT_MS, "ready_ms": R.READY_MS,
                      "deadline_ms": R.DEADLINE_MS, "n_slots": R.N_SLOTS,
                      "pool_capacity_bytes": N_GROUPS * R.N_SLOTS * BITS_PER_CELL / 8},
           "frames": []}

slots = R.build_slots(n_groups=N_GROUPS, bits_per_cell=BITS_PER_CELL)
print(f"容量表: {N_GROUPS} 组 × {R.N_SLOTS} 拍 × {BITS_PER_CELL} bit = "
      f"{N_GROUPS*R.N_SLOTS*BITS_PER_CELL/8:,.0f} B/帧", flush=True)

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
    frame_id = f"val|{i:03d}"
    rows, full_bytes, n_nonempty = build_ledger(x, meta, frame_id, seed=SEL_SEED)
    attach_l2(rows, x)

    # 模块 1：观测装配
    snap = R.assemble_snapshot(meta, rows)

    # 候选包 = 非 ego、非空块
    cands = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    for r in cands:
        r["pkt_id"] = f"{r['src_idx']:02d}_{r['blk_r0']:03d}_{r['blk_c0']:03d}"
        r["nbytes"] = r["billed_bytes"]
        r["link_id"] = f"src{r['src_idx']:02d}"
        r["value"] = R.value_proxy(r["l2"])

    fr = {"frame": frame_id, "N_src": int(N), "full_bytes": int(full_bytes),
          "n_nonempty": int(n_nonempty), "n_cand": len(cands), "runs": []}

    # 无通信约束 oracle：所有候选块全部交付，不经共享信道、不受截止期（A3 的上端点）
    if os.environ.get("ORACLE") == "1":
        all_ids = [r["pkt_id"] for r in cands]
        o_bytes = sum(int(r["nbytes"]) for r in cands)
        o_tc = {"未获调度": 0, "按时交付": len(all_ids), "特征包未送达": 0}
        rec_o = {"frame": frame_id, "budget": None, "strategy": "oracle",
                 "n_cand": len(cands), "n_admitted": len(cands),
                 "admitted_bytes": o_bytes, "n_delivered": len(all_ids),
                 "delivered_bytes": o_bytes, "deliver_ratio": 1.0,
                 "term_counts": o_tc, "cells_used": 0.0, "score": 0.0}
        fr["runs"].append(rec_o)
        summary["frames"].append(rec_o)
        tag_o = f"{frame_id.replace('|','_')}_oracle_None_seed{SEL_SEED}"
        pay_o = {"frame": frame_id, "budget": None, "strategy": "oracle",
                 "seed": SEL_SEED, "arrived_ids": sorted(all_ids),
                 "term_counts": o_tc, "snapshot": snap}
        if os.environ.get("DUMP_TUPLES") == "1":
            pay_o["candidates"] = [
                {"pkt_id": r["pkt_id"], "src_idx": int(r["src_idx"]),
                 "src_type": r.get("src_type"), "is_ego": int(r["is_ego"]),
                 "blk_r0": int(r["blk_r0"]), "blk_c0": int(r["blk_c0"]),
                 "blk_hh": int(r["blk_hh"]), "blk_ww": int(r["blk_ww"]),
                 "nbytes": int(r["nbytes"]), "l2": round(float(r["l2"]), 6),
                 "value": round(float(r["value"]), 6), "order_key": 0.0}
                for r in cands]
            pay_o["admitted_ids"] = sorted(all_ids)
            pay_o["budget_used_bytes"] = o_bytes
        with open(os.path.join(REC_DIR, tag_o + ".json"), "w") as f:
            json.dump(pay_o, f, ensure_ascii=False)

    for budget in BUDGETS + [None]:
        for strat in STRATEGIES:
            if budget is None and strat != "value":
                continue          # 不设上限时各策略等价，只跑一次做参考点
            # ---- 选包（预算决定谁能进队列；策略决定排序键）----
            if strat == "value":                     # 按 L2 绝对值
                order = sorted(cands, key=lambda r: (-r["l2"], r["src_idx"],
                                                     r["blk_r0"], r["blk_c0"]))
                okey = lambda r: -r["l2"]            # noqa: E731
            elif strat == "density":                 # 按 L2 ÷ 字节（每字节价值）
                order = sorted(cands, key=lambda r: (-(r["l2"] / max(r["nbytes"], 1)),
                                                     r["src_idx"], r["blk_r0"],
                                                     r["blk_c0"]))
                okey = lambda r: -(r["l2"] / max(r["nbytes"], 1))   # noqa: E731
            else:                                    # blind：哈希序（盲目抢发）
                order = sorted(cands, key=lambda r: (r["order_key"], r["src_idx"],
                                                     r["blk_r0"], r["blk_c0"]))
                okey = lambda r: r["order_key"]      # noqa: E731
            admitted, used = [], 0
            for r in order:
                if budget is not None and used + r["nbytes"] > budget:
                    continue
                admitted.append(r)
                used += r["nbytes"]

            # ---- 模块 7：账本 ----
            pkts = [{"pkt_id": r["pkt_id"], "link_id": r["link_id"],
                     "nbytes": r["nbytes"], "order_key": okey(r)}
                    for r in admitted]
            scheduled_ids = {p["pkt_id"] for p in pkts}
            allp = [{"pkt_id": r["pkt_id"], "link_id": r["link_id"],
                     "nbytes": r["nbytes"], "order_key": okey(r)}
                    for r in cands]
            led = R.settle_ledger(allp, scheduled_ids, slots,
                                  lambda p: p["order_key"])

            # ---- 模块 8/9：逐包价值（单未来，本版无信道随机性）----
            vmap = {r["pkt_id"]: r["value"] for r in cands}
            dv = [vmap[pid] for pid in led["delivered_ids"]]
            cand_obj = {"name": f"{strat}|{budget}", "per_future": [
                {"delivered_values": dv, "cells": max(led["cells_used"], 1e-9)}]}
            rank = R.aggregate([cand_obj])[0]

            rec = {"frame": frame_id, "budget": budget, "strategy": strat,
                   "n_cand": len(cands), "n_admitted": len(admitted),
                   "admitted_bytes": int(used),
                   "n_delivered": led["n_delivered"],
                   "delivered_bytes": int(led["bytes_delivered"]),
                   "deliver_ratio": round(led["n_delivered"] / max(len(cands), 1), 4),
                   "term_counts": led["term_counts"],
                   "cells_used": round(led["cells_used"], 3),
                   "score": round(rank["score"], 6)}
            fr["runs"].append(rec)
            summary["frames"].append(rec)

            # 落盘：到达块 ID（给 Phase B 用）；文件名带种子，避免多种子互相覆盖
            tag = f"{frame_id.replace('|','_')}_{strat}_{budget}_seed{SEL_SEED}"
            payload = {"frame": frame_id, "budget": budget, "strategy": strat,
                       "seed": SEL_SEED,
                       "arrived_ids": sorted(led["delivered_ids"]),
                       "term_counts": led["term_counts"],
                       "snapshot": snap}
            # DUMP_TUPLES=1 时额外落四元组所需的候选块与该配置的准入集
            if os.environ.get("DUMP_TUPLES") == "1":
                payload["candidates"] = [
                    {"pkt_id": r["pkt_id"], "src_idx": int(r["src_idx"]),
                     "src_type": r.get("src_type"), "is_ego": int(r["is_ego"]),
                     "blk_r0": int(r["blk_r0"]), "blk_c0": int(r["blk_c0"]),
                     "blk_hh": int(r["blk_hh"]), "blk_ww": int(r["blk_ww"]),
                     "nbytes": int(r["nbytes"]), "l2": round(float(r["l2"]), 6),
                     "value": round(float(r["value"]), 6),
                     # 盲目策略的 order_key 是十六进制哈希串，不能强转 float
                     "order_key": (okey(r) if isinstance(okey(r), (int, float))
                                   else str(okey(r)))}
                    for r in cands]
                payload["admitted_ids"] = [r["pkt_id"] for r in admitted]
                payload["budget_used_bytes"] = int(used)
            with open(os.path.join(REC_DIR, tag + ".json"), "w") as f:
                json.dump(payload, f, ensure_ascii=False)

    summary["frames_meta"] = summary.get("frames_meta", [])
    summary["frames_meta"].append({"frame": frame_id, "N_src": int(N),
                                   "full_bytes": int(full_bytes),
                                   "n_cand": len(cands)})
    print(f"帧{i}: N={N} 候选={len(cands)} full={full_bytes:,}B  "
          + " ".join(f"{r['strategy'][0]}{r['budget']}={r['n_delivered']}/{len(cands)}"
                     for r in fr["runs"]), flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print(f"记录目录 {REC_DIR}")

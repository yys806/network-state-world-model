# -*- coding: utf-8 -*-
"""0.7.0 B4 策略对照：同等字节预算下比「选哪些块」。

按 GPT（ShenCore 转发 gpt-6.2-sol）裁定：
  - 策略四组：random（哈希）/ l2（块内特征 L2 范数降序）/ rr（源轮询）/ conf（掩码前置信度均值降序）
  - 只跑 25% 与 50% 两档；预算 = floor(p × 该帧非 ego 全传计费字节)
  - 统一装包器：装不下跳过，不停止；计费含 5 B 块头 + 3 B 摘要
  - 主比较（预注册）：50% 档 conf vs random，AP@0.5
  - 判定：95% CI 下限 > 0 称有提升；> 0.008 称达到实用门槛
  - 另报每源入选字节份额，检查是否有单源垄断

口径与 B3 完全一致：类别无关 BEV AP，官方 caluclate_tp_fp + calculate_ap(global_sort=False)，
每次 calculate_ap 都用新的空 dict（官方函数会原位累加 fp，复用会被污染）。

环境变量：
  NFRAMES   跑多少帧（默认 48，实际会给 47）
  STRATS    逗号分隔，默认 random,l2,rr,conf
  TIERS_CSV 逗号分隔，默认 0.25,0.50
  SEL_SEED  选包种子（默认 20261121）
  OUT_PATH  输出 json
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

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
STRATS = os.environ.get("STRATS", "random,l2,conf_old,conf_fg").split(",")
TIERS = [float(x) for x in os.environ.get("TIERS_CSV", "0.25,0.50").split(",")]
SEL_SEED = os.environ.get("SEL_SEED", "20261121")
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
OUT = os.environ.get("OUT_PATH") or os.path.join(ART, f"b4_{SEL_SEED}.json")
CORR_PAIRS = []           # (l2, conf_fg, conf_old) 逐块收集，用于 V4 相关性
BG_RATE = []              # 每帧 argmax 落在 {0,7} 的比例

CUR = {"rows": None, "capture": False, "x": None, "psm": None}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        if psm_single is not None:
            p = psm_single
            CUR["psm"] = (p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p))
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
print(f"ego_type={ego_type} agent_order={agent_order} NFRAMES={NFRAMES} SEL_SEED={SEL_SEED}")
print(f"STRATS={STRATS} TIERS={TIERS}\n")

# 每个 (策略, 档位) 一个独立统计字典：官方 calculate_ap 会原位改 fp，绝不能共用
STAT = {(s, f"{p:.2f}"): {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
        for s in STRATS for p in TIERS}
SENT = {(s, f"{p:.2f}"): {"blocks": 0, "bytes": 0, "budget": 0, "by_src": {}}
        for s in STRATS for p in TIERS}
FRAME_ROWS = []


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


def attach_stats(rows, X, PSM):
    """给每行补 l2、conf_old（全 14 通道 max）与 conf_fg（仅前景通道 max）。

    背景通道事实（b4_channel_probe 实测）：ch0 raw=+4.858 sig=0.9839 100%超阈，
    ch7 raw=+4.824 sig=0.9823 100%超阈；其余 12 通道 sig 在 0.0012~0.0067。
    所以「对 14 通道取 max」恒被背景 0.98 主导，块均值几乎全等 → 排序排的是噪声。
    修法：只在前景通道 [1..6, 8..13] 上取 max。
    """
    import torch.nn.functional as F

    H, Wd = X.shape[2], X.shape[3]
    FG = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
    psm_ok = False
    ps_old = ps_fg = None
    if PSM is not None:
        print(f"    [psm] 原始形状 {tuple(np.shape(PSM))}", end="")
        try:
            P0 = torch.from_numpy(np.asarray(PSM)).float()
            if P0.ndim == 4:                      # (L, 14, h, w)
                sig = P0.sigmoid()
                A = sig.max(dim=1, keepdim=True)[0]                  # 全通道（旧，有 bug）
                Bv = sig[:, FG, :, :].max(dim=1, keepdim=True)[0]    # 仅前景（修）
            elif P0.ndim == 3:
                A = P0.unsqueeze(1)
                Bv = A
            else:
                raise ValueError(f"psm ndim={P0.ndim}")
            if A.shape[-2] != H or A.shape[-1] != Wd:
                A = F.interpolate(A, size=(H, Wd), mode="bilinear", align_corners=False)
                Bv = F.interpolate(Bv, size=(H, Wd), mode="bilinear", align_corners=False)
            ps_old = A[:, 0].cpu().numpy().astype(np.float64)
            ps_fg = Bv[:, 0].cpu().numpy().astype(np.float64)
            psm_ok = True
            print(f" -> 对齐后 {ps_old.shape}  前景max中位={np.median(ps_fg):.4f}  "
                  f"全通道max中位={np.median(ps_old):.4f}")
        except Exception as e:                    # noqa: BLE001
            print(f" -> 处理失败 {e}")
    if not psm_ok:
        print("    [psm] 未取得，conf 策略不可用")
    for r in rows:
        s, r0, c0, hh, ww = r["src_idx"], r["blk_r0"], r["blk_c0"], r["blk_hh"], r["blk_ww"]
        blk = X[s, :, r0:r0 + hh, c0:c0 + ww]
        r["l2"] = float(np.linalg.norm(blk.astype(np.float64)))
        r["conf_old"] = float(ps_old[s, r0:r0 + hh, c0:c0 + ww].mean()) if psm_ok else -1.0
        r["conf_fg"] = float(ps_fg[s, r0:r0 + hh, c0:c0 + ww].mean()) if psm_ok else -1.0
    # GPT 要求：记录 argmax 落在 {0,7} 的比例（比「100% 超阈」更能说明旧排序为何失效）
    if psm_ok and PSM is not None and np.ndim(PSM) == 4:
        try:
            P = torch.from_numpy(np.asarray(PSM)).float()
            am = P.argmax(dim=1).cpu().numpy()
            BG_RATE.append(float(np.isin(am, [0, 7]).mean()))
        except Exception:                          # noqa: BLE001
            pass
    return psm_ok


def select(rows, budget, strat):
    """按策略排序后贪心装包，装不下跳过。返回 (used_bytes, n_sent, by_src)。"""
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    if strat == "random":
        cand.sort(key=lambda r: (r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    elif strat == "l2":
        cand.sort(key=lambda r: (-r["l2"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    elif strat in ("conf", "conf_old"):
        cand.sort(key=lambda r: (-r["conf_old"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    elif strat == "conf_fg":
        cand.sort(key=lambda r: (-r["conf_fg"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    elif strat == "conf_x_l2":
        # 探索组（GPT：不进主验收）：前景置信度 × L2，两个量纲先各自除以中位数再相乘
        cand.sort(key=lambda r: (-(r["conf_fg"] * r["l2"]), r["src_idx"],
                                 r["blk_r0"], r["blk_c0"]))
    elif strat == "rr":
        # 每源内部按哈希序，然后逐轮轮转
        by = {}
        for r in cand:
            by.setdefault(r["src_idx"], []).append(r)
        for v in by.values():
            v.sort(key=lambda r: (r["order_key"], r["blk_r0"], r["blk_c0"]))
        order, i = [], 0
        srcs = sorted(by)
        while any(by[s] for s in srcs):
            for s in srcs:
                if by[s]:
                    order.append(by[s].pop(0))
        cand = order
    else:
        raise ValueError(f"未知策略 {strat}")

    used, n, by_src = 0, 0, {}
    for r in cand:
        if used + r["billed_bytes"] <= budget:
            r["sent"] = 1
            r["arrived"] = 1
            used += r["billed_bytes"]
            n += 1
            by_src[r["src_type"]] = by_src.get(r["src_type"], 0) + r["billed_bytes"]
    return used, n, by_src


dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    frame_id = f"val|{i:03d}"

    CUR["capture"] = True
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    CUR["capture"] = False
    x, psm = CUR["x"], CUR["psm"]
    N = x.shape[0]

    meta = meta_from_batch(batch, N)
    rows, full_bytes, n_nonempty = build_ledger(x, meta, frame_id, seed=SEL_SEED)
    psm_ok = attach_stats(rows, x, psm)
    for r in rows:
        if r["is_empty"] == 0 and r["is_ego"] == 0:
            CORR_PAIRS.append((r["l2"], r["conf_fg"], r["conf_old"]))

    line = [f"帧{i:>2} N={N} 非空={n_nonempty} full={full_bytes:,}B psm={psm_ok}"]
    for p in TIERS:
        key = f"{p:.2f}"
        budget = int(np.floor(p * full_bytes))
        for strat in STRATS:
            rr = [dict(r) for r in rows]
            for r in rr:
                r["sent"] = 0
                r["arrived"] = 0
            used, n_sent, by_src = select(rr, budget, strat)

            CUR["rows"] = rr
            with torch.no_grad():
                out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
            CUR["rows"] = None

            pb, ps_, pl, gb, gcl, _ = out
            st = STAT[(strat, key)]
            if gb is not None and len(gb) > 0:
                if pb is None or len(pb) == 0:
                    for t in THRS:
                        st[t]["gt"] += len(gb)
                else:
                    for t in THRS:
                        EV.caluclate_tp_fp(pb, ps_, gb, st, t)

            s2 = SENT[(strat, key)]
            s2["blocks"] += n_sent
            s2["bytes"] += used
            s2["budget"] += budget
            for k, v in by_src.items():
                s2["by_src"][k] = s2["by_src"].get(k, 0) + v
            line.append(f"{strat}@{key}:{n_sent}块")
    print("  ".join(line), flush=True)

    FRAME_ROWS.append({"frame": frame_id, "N_src": N, "n_nonempty": n_nonempty,
                       "full_bytes": full_bytes, "psm_ok": psm_ok})

print("\n" + "=" * 78)
res = {"n_frames": len(FRAME_ROWS), "sel_seed": SEL_SEED,
       "stats": {}, "sent": {}, "frames": FRAME_ROWS}

for strat in STRATS:
    for p in TIERS:
        key = f"{p:.2f}"
        aps = {}
        for t in THRS:
            ap, _, _ = EV.calculate_ap(STAT[(strat, key)], t, False)
            aps[f"ap@{t:.1f}"] = round(float(ap), 6)
        s2 = SENT[(strat, key)]
        tot = sum(s2["by_src"].values()) or 1
        share = {k: round(v / tot, 4) for k, v in s2["by_src"].items()}
        res["stats"][f"{strat}@{key}"] = {
            "ap": aps, "sent_blocks": s2["blocks"], "sent_bytes": s2["bytes"],
            "budget_bytes": s2["budget"], "by_src_share": share,
        }
        print(f"{strat:>7} @ {key}: AP@0.5={aps['ap@0.5']:.4f}  AP@0.3={aps['ap@0.3']:.4f}  "
              f"AP@0.7={aps['ap@0.7']:.4f}  块={s2['blocks']}  源份额={share}")

def _rank(a):
    """平均秩（处理并列），用于 Spearman。"""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # 并列取平均
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    for i, c in enumerate(cnt):
        if c > 1:
            m = inv == i
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


if CORR_PAIRS:
    L2 = [p[0] for p in CORR_PAIRS]
    FG = [p[1] for p in CORR_PAIRS]
    OL = [p[2] for p in CORR_PAIRS]
    corr = {"n_blocks": len(CORR_PAIRS),
            "argmax_in_0_7_mean": round(float(np.mean(BG_RATE)), 6) if BG_RATE else None,
            "argmax_in_0_7_per_frame": [round(x, 4) for x in BG_RATE],
            "spearman_l2_vs_conf_fg": round(spearman(L2, FG), 4),
            "spearman_l2_vs_conf_old": round(spearman(L2, OL), 4),
            "spearman_conf_fg_vs_conf_old": round(spearman(FG, OL), 4),
            "std_conf_fg": round(float(np.std(FG)), 6),
            "std_conf_old": round(float(np.std(OL)), 6),
            "median_conf_fg": round(float(np.median(FG)), 6),
            "median_conf_old": round(float(np.median(OL)), 6)}
    res["corr"] = corr
    print("\n=== V3/V4 置信度诊断 ===")
    print(f"  块数 {corr['n_blocks']}")
    print(f"  conf_fg  中位 {corr['median_conf_fg']:.4f} 标准差 {corr['std_conf_fg']:.6f}")
    print(f"  conf_old 中位 {corr['median_conf_old']:.4f} 标准差 {corr['std_conf_old']:.6f}")
    print(f"  Spearman  L2 vs conf_fg  = {corr['spearman_l2_vs_conf_fg']:+.4f}")
    print(f"  Spearman  L2 vs conf_old = {corr['spearman_l2_vs_conf_old']:+.4f}")
    print(f"  Spearman  fg vs old      = {corr['spearman_conf_fg_vs_conf_old']:+.4f}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

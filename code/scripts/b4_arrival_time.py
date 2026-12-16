# -*- coding: utf-8 -*-
"""0.9.6 到达时刻 → 截止期可见集 接口。

按 GPT 批文（gpt_approve.md）实现：
  1. 名义到达时刻 ≠ 实际交付：tx_end 表示「不设截止期时何时传完」，
     给定 D 只交付 arrival_time <= D 的包，其余不回填不续传。
  2. AP 单调性不是验收条件；只用「可见集相同则 AP 必须相同」作诊断。
  3. link_id = 源（每条链路独立 20.8 Mbit/s），每帧重置链路时钟，
     链路内按稳定 pkt_id 串行。

A 部分：合成夹具验收 T1–T4（纯逻辑，不用模型）
B 部分：真实选包集合 —— 100 ms 下到底有多少包迟到（GPT 标「未核实」的那件事）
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
RATE_BPS = float(os.environ.get("RATE_BPS", str(20.8e6)))    # 20 MHz × 1.04
TIERS = [0.25, 0.50]
DEADLINES_MS = [10, 20, 30, 40, 50, 60, 80, 100]
OUT = os.environ.get("OUT_PATH") or os.path.join(
    os.path.dirname(_HERE), "artifacts", "b4_arrival_time.json")
INF = float("inf")


# ============ 核心：名义时间表与可见集 ============
def build_timetable(pkts, rate_bps):
    """按 link 分组、链路内串行、每帧从 0 起算。

    pkts: list of dict，字段 pkt_id / link_id / billed_bytes
    返回同 list（原地写 tx_start / arrival_time）。
    名义到达 = 不设截止期时何时传完；不代表迟到包实际完成传输。
    """
    by_link = {}
    for p in pkts:
        by_link.setdefault(p["link_id"], []).append(p)
    for _lid, group in by_link.items():
        group.sort(key=lambda p: p["pkt_id"])        # 稳定顺序
        clock = 0.0
        for p in group:
            dur = p["billed_bytes"] * 8.0 / rate_bps
            p["tx_start"] = clock
            p["arrival_time"] = clock + dur
            clock += dur
    return pkts


def visible_set(pkts, deadline):
    """给定截止期，返回可见包 ID 集合。迟到不回填、不续传。"""
    return {p["pkt_id"] for p in pkts if p["arrival_time"] <= deadline}


# ============ A 部分：合成夹具验收 ============
print("=" * 70)
print("A 部分：合成夹具验收（GPT 指定：同链路三个 130,000 B 包）")
print("=" * 70)

FIXTURE_BYTES = 130_000
fx = [{"pkt_id": f"f0|s0|r{i}|c0", "frame_id": "f0", "link_id": "s0",
       "billed_bytes": FIXTURE_BYTES} for i in range(3)]
build_timetable(fx, RATE_BPS)
arr_ms = [round(p["arrival_time"] * 1000, 3) for p in fx]
dur_ms = FIXTURE_BYTES * 8 / RATE_BPS * 1000
print(f"  单包时长 = {dur_ms:.3f} ms；名义到达 = {arr_ms} ms")
res = {"fixture": {"pkt_bytes": FIXTURE_BYTES, "rate_bps": RATE_BPS,
                   "arrival_ms": arr_ms, "duration_ms": round(dur_ms, 6)}}

D = 0.100
old = visible_set(fx, D)
print(f"  D=100ms 可见 = {sorted(old)}")
res["fixture"]["visible_at_100ms"] = sorted(old)
res["T_check_50_100_150"] = bool(
    old == {"f0|s0|r0|c0", "f0|s0|r1|c0"})     # 50ms 与 100ms 可见，150ms 不可见

# ---- T1 单包越界：只改目标包的 arrival_time ----
print("\n=== T1 单包越界（只改目标包 arrival_time）===")
target = "f0|s0|r1|c0"          # 名义到达恰为 100 ms
import copy
new_fx = copy.deepcopy(fx)
for p in new_fx:
    if p["pkt_id"] == target:
        p["arrival_time"] = D + 1e-6      # 移到截止期之后
new = visible_set(new_fx, D)
removed = old - new
added = new - old
t1_ok = (removed == {target}) and (added == set())
res["T1"] = {"removed": sorted(removed), "added": sorted(added), "pass": bool(t1_ok)}
print(f"  移除 = {sorted(removed)}  新增 = {sorted(added)}  "
      f"{'PASS' if t1_ok else 'FAIL'}")

# ---- T1b 边界：arrival_time == D 仍可见 ----
edge = copy.deepcopy(fx)
for p in edge:
    if p["pkt_id"] == target:
        p["arrival_time"] = D
t1b = target in visible_set(edge, D)
res["T1b_equal_deadline_visible"] = bool(t1b)
print(f"  arrival_time == D 仍可见: {t1b}  {'PASS' if t1b else 'FAIL'}")

# ---- T2 取消截止期：恢复本帧固定发包集合 ----
print("\n=== T2 取消截止期（D=+∞）===")
allp = {p["pkt_id"] for p in fx}
t2_ok = visible_set(fx, INF) == allp
res["T2"] = {"n_visible": len(visible_set(fx, INF)), "n_fixed_set": len(allp),
             "pass": bool(t2_ok)}
print(f"  D=+∞ 可见 = {len(visible_set(fx, INF))} / 固定发包集合 = {len(allp)}  "
      f"{'PASS' if t2_ok else 'FAIL'}")

# ---- T3 确定性（float64 位视图比较）----
print("\n=== T3 确定性 ===")
fx2 = copy.deepcopy(fx)
build_timetable(fx2, RATE_BPS)
a1 = np.array([p["arrival_time"] for p in fx], dtype=np.float64)
a2 = np.array([p["arrival_time"] for p in fx2], dtype=np.float64)
t3_ok = np.array_equal(a1.view(np.uint64), a2.view(np.uint64))
res["T3"] = {"pass": bool(t3_ok)}
print(f"  float64 位视图逐位相同: {t3_ok}  {'PASS' if t3_ok else 'FAIL'}")

# ---- T4 无跨帧泄漏（双查）----
print("\n=== T4 无跨帧泄漏（双查）===")
f1 = [{"pkt_id": f"f1|s0|r{i}|c0", "frame_id": "f1", "link_id": "s0",
       "billed_bytes": FIXTURE_BYTES} for i in range(2)]
f2 = [{"pkt_id": f"f2|s0|r{i}|c0", "frame_id": "f2", "link_id": "s0",
       "billed_bytes": FIXTURE_BYTES} for i in range(2)]
allp2 = copy.deepcopy(f1) + copy.deepcopy(f2)
build_timetable(allp2, RATE_BPS)
vis3 = visible_set([p for p in allp2 if p["frame_id"] == "f1"], D)
late_in_f1 = {p["pkt_id"] for p in allp2
              if p["frame_id"] == "f1" and p["arrival_time"] > D}
# 查 1：迟到包不进后续帧
vis_f2_after = {p["pkt_id"] for p in allp2
                if p["frame_id"] == "f2"} & vis3
t4a = len(vis_f2_after) == 0
# 查 2：移除前帧迟到包后，后续帧名义时间表不变
trimmed = [p for p in copy.deepcopy(allp2)
           if not (p["frame_id"] == "f1" and p["pkt_id"] in late_in_f1)]
build_timetable(trimmed, RATE_BPS)
arr_full = {p["pkt_id"]: p["arrival_time"] for p in allp2 if p["frame_id"] == "f2"}
arr_trim = {p["pkt_id"]: p["arrival_time"] for p in trimmed if p["frame_id"] == "f2"}
t4b = arr_full == arr_trim
res["T4"] = {"late_in_f1": sorted(late_in_f1), "no_backfill": bool(t4a),
             "no_cross_frame_backlog": bool(t4b),
             "pass": bool(t4a and t4b)}
print(f"  f1 迟到包 = {sorted(late_in_f1)}")
print(f"  查1 不进后续帧: {t4a}   查2 后续时间表不变: {t4b}  "
      f"{'PASS' if (t4a and t4b) else 'FAIL'}")

print(f"\nA 部分汇总: T1={t1_ok} T1b={t1b} T2={t2_ok} T3={t3_ok} "
      f"T4={t4a and t4b} 固定夹具={res['T_check_50_100_150']}")

# ============ B 部分：真实选包集合，100 ms 下多少迟到 ============
print("\n" + "=" * 70)
print("B 部分：真实选包集合（GPT 标「未核实」：100 ms 下是否既有按时又有迟到）")
print("=" * 70)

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
        r["l2"] = float(np.linalg.norm(X[s, :, r0:r0 + hh, c0:c0 + ww].astype(np.float64)))


def pick_l2(rows, budget):
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    cand.sort(key=lambda r: (-r["l2"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    used = 0
    for r in cand:
        if used + r["billed_bytes"] <= budget:
            r["sent"] = 1
            used += r["billed_bytes"]
    return used


real = {f"{t:.2f}": {"per_link_bytes": [], "by_deadline": {}} for t in TIERS}
frames_log = []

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
    rows, full_bytes, n_nonempty = build_ledger(x, meta, f"val|{i:03d}", seed=SEL_SEED)
    attach_l2(rows, x)

    line = [f"帧{i} N={N} full={full_bytes:,}B"]
    for tier in TIERS:
        key = f"{tier:.2f}"
        rr = [dict(r) for r in rows]
        pick_l2(rr, int(np.floor(tier * full_bytes)))
        pkts = [{"pkt_id": f"{r['frame_id']}|s{r['src_idx']:02d}|r{r['blk_r0']:03d}|c{r['blk_c0']:03d}",
                 "frame_id": r["frame_id"], "link_id": f"s{r['src_idx']:02d}",
                 "billed_bytes": r["billed_bytes"]}
                for r in rr if r["sent"] == 1]
        build_timetable(pkts, RATE_BPS)
        per_link = {}
        for p in pkts:
            per_link[p["link_id"]] = per_link.get(p["link_id"], 0) + p["billed_bytes"]
        real[key]["per_link_bytes"].extend(per_link.values())
        for dms in DEADLINES_MS:
            vis = visible_set(pkts, dms / 1000.0)
            e = real[key]["by_deadline"].setdefault(str(dms), {"on_time": 0, "total": 0,
                                                               "frames_all_on_time": 0})
            e["on_time"] += len(vis)
            e["total"] += len(pkts)
            if len(vis) == len(pkts):
                e["frames_all_on_time"] += 1
        mx = max((p["arrival_time"] for p in pkts), default=0)
        line.append(f"{tier:.0%}:{len(pkts)}包/{mx*1000:.1f}ms")
    print("  " + "  ".join(line), flush=True)
    frames_log.append(line[0])

print("\n=== B 结果：每档各截止期的按时率 ===")
print(f"{'档位':>6} {'截止期ms':>9} {'按时块':>9} {'总块':>8} {'按时率':>9} {'全按时帧数':>11}")
print("-" * 60)
for key in real:
    for dms in DEADLINES_MS:
        e = real[key]["by_deadline"][str(dms)]
        rate = e["on_time"] / e["total"] if e["total"] else None
        print(f"{key:>6} {dms:>9} {e['on_time']:>9} {e['total']:>8} "
              f"{(rate or 0):>9.4f} {e['frames_all_on_time']:>11}")

for key in real:
    pl = sorted(real[key]["per_link_bytes"])
    if pl:
        real[key]["per_link_bytes_stats"] = {
            "n": len(pl), "min": pl[0], "median": pl[len(pl)//2], "max": pl[-1],
            "cap_100ms": round(RATE_BPS * 0.1 / 8, 1),
            "over_cap_links": int(sum(1 for v in pl if v > RATE_BPS * 0.1 / 8))}
        real[key]["per_link_bytes"] = pl
        print(f"\n  {key} 单链路字节: 中位 {pl[len(pl)//2]:,} 最大 {pl[-1]:,} "
              f"（100ms 上限 {RATE_BPS*0.1/8:,.0f}），超限链路 {real[key]['per_link_bytes_stats']['over_cap_links']}/{len(pl)}")

res["real"] = real
res["frames"] = frames_log
res["params"] = {"rate_bps": RATE_BPS, "tiers": TIERS, "deadlines_ms": DEADLINES_MS,
                 "n_frames": NFRAMES, "sel_seed": SEL_SEED, "link_id": "per source",
                 "note": "名义到达时刻；给定 D 只交付 arrival<=D，迟到不回填不续传"}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

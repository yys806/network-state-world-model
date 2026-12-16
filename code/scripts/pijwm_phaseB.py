# -*- coding: utf-8 -*-
"""PIJWM 1.0.0 Phase B：按 Phase A 的到达集重建特征 → 跑检测 → AP。

读 phaseA 落的 arrived_ids，重建后推理，算类别无关 BEV AP（官方口径）。

口径（0.2.5/0.6.6 已确认）：
  - 官方 caluclate_tp_fp + calculate_ap(global_sort_detections=False)
  - fp 原位累加，故每个统计组必须用**新的空 dict**
  - 是 BEV 平面 IoU，不是 3D IoU
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import glob
import copy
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
from opencood.utils import common_utils as CU  # noqa: E402

from b3_core import build_ledger, reconstruct  # noqa: E402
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
THRS = [0.30, 0.50, 0.70]
ART = os.path.join(os.path.dirname(_HERE), "artifacts")
REC_DIR = os.path.join(ART, "pijwm_records")
OUT = os.environ.get("OUT_PATH") or os.path.join(ART, "pijwm_phaseB.json")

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


# 收集所有记录，按 (budget, strategy) 聚合成统计组
ONLY = os.environ.get("ONLY_STRATS", "")          # 逗号分隔，限定只跑这些策略
recs = sorted(glob.glob(os.path.join(REC_DIR, "*.json")))
print(f"找到 {len(recs)} 条记录", flush=True)
by_key = {}
for p in recs:
    d = json.load(open(p, encoding="utf-8"))
    if ONLY and d["strategy"] not in ONLY.split(","):
        continue
    if os.environ.get("SEED_ONLY") and str(d.get("seed", "")) != os.environ["SEED_ONLY"]:
        continue
    key = f"{d['strategy']}|{d['budget']}"
    if d.get("seed"):
        key = f"{key}|s{d['seed']}"
    by_key.setdefault(key, []).append(d)
print(f"参与统计的组: {sorted(by_key)}", flush=True)

STAT = {k: {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}
        for k in by_key}
META = {k: {"n_frames": 0, "n_delivered": 0} for k in by_key}
# 逐帧统计：配对 bootstrap 的重采样单位是「帧」，必须留这一层
PER = {k: {str(t): [] for t in THRS} for k in by_key}
GTI = {}          # DUMP_GTIOU=1 时存每个真值框的最大 IoU 与对应分数
BOXES = {}        # DUMP_BOXES=1 时存该帧 GT 与预测框的 BEV 底面四角
_DUMP_FRAMES = [x.strip() for x in os.environ.get("DUMP_FRAMES", "").split(",") if x.strip()]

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
    base_rows, full_bytes, _ = build_ledger(x, meta, frame_id, seed=SEL_SEED)
    for r in base_rows:
        r["pkt_id"] = f"{r['src_idx']:02d}_{r['blk_r0']:03d}_{r['blk_c0']:03d}"

    for key, items in by_key.items():
        rec = next((d for d in items if d["frame"] == frame_id), None)
        if rec is None:
            continue
        arrived = set(rec["arrived_ids"])
        rows = [dict(r) for r in base_rows]
        for r in rows:
            r["sent"] = 1 if r["pkt_id"] in arrived else 0
            r["arrived"] = r["sent"]
        CUR["rows"] = rows
        with torch.no_grad():
            out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
        CUR["rows"] = None
        pb, ps, pl, gb, gcl, _ = out
        st = STAT[key]
        before = {t: len(st[t]["fp"]) for t in THRS}
        gt_before = {t: st[t]["gt"] for t in THRS}
        if gb is not None and len(gb) > 0:
            if pb is None or len(pb) == 0:
                for t in THRS:
                    st[t]["gt"] += len(gb)
            else:
                for t in THRS:
                    EV.caluclate_tp_fp(pb, ps, gb, st, t)
        for t in THRS:
            PER[key][str(t)].append({
                "frame": frame_id,
                "fp": list(st[t]["fp"][before[t]:]),
                "tp": list(st[t]["tp"][before[t]:]),
                "score": list(st[t]["score"][before[t]:]) if len(st[t]["score"]) > before[t] else [],
                "gt": int(st[t]["gt"] - gt_before[t])})
        # DUMP_GTIOU=1：导出每个真值框的最大 IoU 与对应检测分数（标签稀的最小补救，不重训）
        if os.environ.get("DUMP_GTIOU") == "1" and gb is not None and len(gb) > 0:
            try:
                if pb is None or len(pb) == 0:
                    gti = [{"max_iou": 0.0, "score": None, "has_det": False}
                           for _ in range(len(gb))]
                else:
                    dp = list(CU.convert_format(CU.torch_tensor_to_numpy(pb)))
                    gp = list(CU.convert_format(CU.torch_tensor_to_numpy(gb)))
                    sc = CU.torch_tensor_to_numpy(ps)
                    gti = []
                    for g in gp:
                        best, bi = 0.0, -1
                        for j, d in enumerate(dp):
                            iou = float(CU.compute_iou(d, [g])[0])
                            if iou > best:
                                best, bi = iou, j
                        gti.append({"max_iou": round(best, 6),
                                    "score": None if bi < 0 else round(float(sc[bi]), 6),
                                    "has_det": bi >= 0,
                                    "hit@0.3": best >= 0.3, "hit@0.5": best >= 0.5,
                                    "hit@0.7": best >= 0.7})
                GTI.setdefault(key, []).append({"frame": frame_id, "gts": gti})
            except Exception as e:  # 不因诊断项中断主流程
                print(f"  [GTIOU 跳过] {key} {frame_id}: {e}", flush=True)
        # DUMP_BOXES=1：导出该帧 GT 与预测框的 BEV 底面四角（只读导出，不改统计）
        if (os.environ.get("DUMP_BOXES") == "1"
                and (not _DUMP_FRAMES or frame_id in _DUMP_FRAMES)):
            try:
                def _corners_xy(b):
                    a = CU.torch_tensor_to_numpy(b).reshape(-1, 8, 3)
                    return [[[round(float(p[0]), 4), round(float(p[1]), 4)] for p in box[:4]]
                            for box in a]

                gt_xy = _corners_xy(gb) if (gb is not None and len(gb) > 0) else []
                pr_xy = _corners_xy(pb) if (pb is not None and len(pb) > 0) else []
                sc = (list(map(float, CU.torch_tensor_to_numpy(ps)))
                      if (ps is not None and len(ps) > 0) else [])
                cl = (list(map(int, CU.torch_tensor_to_numpy(pl).ravel()))
                      if (pl is not None and len(pl) > 0) else [])
                BOXES.setdefault(key, []).append({
                    "frame": frame_id, "n_gt": len(gt_xy), "n_pred": len(pr_xy),
                    "gt_corners": gt_xy, "pred_corners": pr_xy,
                    "pred_score": [round(v, 6) for v in sc],
                    "pred_cls": cl,
                    "arrived_ids": sorted(arrived),
                })
            except Exception as e:  # 诊断项失败不中断主流程
                print(f"  [BOXES 跳过] {key} {frame_id}: {e}", flush=True)
        META[key]["n_frames"] += 1
        META[key]["n_delivered"] += len(arrived)
    print(f"帧{i} 完成 [{i+1}/{NFRAMES}]", flush=True)

# 注意：calculate_ap 会原地累加 fp/tp（eval_utils_airv2x.py:138-148 的 cumsum），
# 同一 dict 反复调用会指数级膨胀。所以循环内一律不算 AP，只落原始统计量。
res = {}
print("\n=== 结果 ===", flush=True)
print(f"{'配置':>18} {'AP@0.3':>8} {'AP@0.5':>8} {'AP@0.7':>8} {'帧':>4} {'送块':>7}",
      flush=True)
print("-" * 62, flush=True)


def _sort_key(s):
    parts = s.split("|")
    strat, bud = parts[0], parts[1]
    seed = parts[2] if len(parts) > 2 else ""
    return (strat, 10 ** 12 if bud == "None" else int(bud), seed)


for key in sorted(by_key, key=_sort_key):
    aps = {}
    for t in THRS:
        # 用深拷贝算，避免原地累加污染 STAT（便于日后离线复算）
        ap, _, _ = EV.calculate_ap(copy.deepcopy(STAT[key]), t, False)
        aps[f"ap@{t:.1f}"] = round(float(ap), 6)
    res[key] = {**aps, "n_frames": META[key]["n_frames"],
                "n_delivered": META[key]["n_delivered"]}
    print(f"{key:>18} {aps['ap@0.3']:>8.4f} {aps['ap@0.5']:>8.4f} "
          f"{aps['ap@0.7']:>8.4f} {META[key]['n_frames']:>4} "
          f"{META[key]['n_delivered']:>7}", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    out_obj = {"results": res, "n_frames": NFRAMES, "per_frame": PER,
               "raw_stats": {k: {str(t): {"n_fp": len(v[t]["fp"]),
                                          "n_tp": len(v[t]["tp"]),
                                          "gt": v[t]["gt"]} for t in THRS}
                             for k, v in STAT.items()},
               "metric": "类别无关 BEV AP；官方 caluclate_tp_fp + calculate_ap(global_sort=False)",
               "note": "AP 只作诊断量；单场景 12 帧，不外推"}
    if GTI:
        out_obj["gt_iou"] = GTI
        out_obj["gt_iou_note"] = ("每个真值框对所有检测框的最大 IoU 与对应分数；"
                                  "用于标签稀的诊断，不参与 AP 计算")
    if BOXES:
        out_obj["boxes"] = BOXES
        out_obj["boxes_note"] = ("GT 与预测框的 BEV 底面四角（特征格坐标 × 0.4 m 后的米制坐标）；"
                                 "仅供空间定性图，不参与任何统计")
    json.dump(out_obj, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}", flush=True)

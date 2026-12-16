# -*- coding: utf-8 -*-
"""0.3.8 B3 真数据账本：在真实特征上逐块记账，拿到每帧 full_bytes。

按 GPT 裁定（0.3.7）：
  - full_bytes = Σ非空块(payload + 5 B)，零块不计 payload 也不计头部
  - 逐帧核对「全传实扣 == full_bytes」
  - 先列 6 个原始值，再报中位数与 p10/p90（注明分位算法）
  - 旧数（930 KB / 1.2 MB）只作历史粗估，不作基准

输出：
  code/artifacts/b3_ledger/ledger_f{frame}.csv   逐块账本
  code/artifacts/b3_ledger/frames.json           逐帧汇总
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import csv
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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

from b3_core import HDR_BYTES, build_ledger, select_blocks, bias_report  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
NFRAMES = int(os.environ.get("NFRAMES", "6"))
ART = "/mnt/d/shen/PKU/PIJWM/code/artifacts/b3_ledger"

CAP = {}
_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    CAP["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    CAP["record_len"] = record_len.detach().cpu().tolist() if hasattr(record_len, "detach") else record_len
    return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)


W.Where2comm.forward = _patched

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

# 源元数据：agent_order 由 ego_type 决定；eval 模式下 ego 是场景字典第一个 agent
agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")
print(f"ego_type={ego_type}  agent_order={agent_order}")

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

os.makedirs(ART, exist_ok=True)
frames = []

for i, batch in enumerate(dl):
    if i >= NFRAMES:
        break
    CAP.clear()
    with torch.no_grad():
        inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    if "x" not in CAP:
        print(f"帧 {i}: 未捕获特征，跳过")
        continue

    x = CAP["x"]
    N, C, H, W_ = x.shape
    # 源类型数量：batch['ego']['vehicle'|'rsu'|'drone']['record_len']
    ego_node = batch["ego"]
    counts = {}
    for t in agent_order:
        node = ego_node.get(t, {})
        rl = node.get("record_len", None)
        if rl is None:
            counts[t] = 0
        else:
            v = rl.detach().cpu().numpy() if hasattr(rl, "detach") else np.asarray(rl)
            counts[t] = int(np.asarray(v).ravel()[0]) if np.asarray(v).size else 0
    print(f"  源类型计数: {counts}（合计 {sum(counts.values())}，特征 N_src={N}）")
    # 构造 src_meta：按 agent_order 顺序铺开；ego 是 ego_type 那类的第一个
    src_meta = []
    s = 0
    for t in agent_order:
        for k in range(counts.get(t, 0)):
            if s >= N:
                break
            is_ego = (t == ego_type and k == 0)
            src_meta.append({"src_idx": s, "src_type": t, "is_ego": is_ego,
                             "agent_id": f"{t}_{k}"})
            s += 1
    if len(src_meta) < N:
        for extra in range(len(src_meta), N):
            src_meta.append({"src_idx": extra, "src_type": "unknown", "is_ego": False,
                             "agent_id": f"unknown_{extra}"})
    elif len(src_meta) > N:
        src_meta = src_meta[:N]

    frame_id = f"val|{i:03d}"
    rows, full_bytes, n_nonempty = build_ledger(x, src_meta, frame_id)

    # 逐帧对账：全传实扣必须等于 full_bytes
    rws = [dict(r) for r in rows]
    used = select_blocks(rws, 10**12)
    recon_ok = (used == full_bytes)

    # 头部总额
    hdr_total = sum(HDR_BYTES for r in rows if not r["is_empty"] and not r["is_ego"])
    payload_total = sum(r["payload_bytes"] for r in rows if not r["is_empty"] and not r["is_ego"])

    # 落 CSV
    csv_path = os.path.join(ART, f"ledger_{frame_id.replace('|','_')}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    fr = {
        "frame_id": frame_id,
        "frame_index": i,
        "N_src": int(N),
        "counts": counts,
        "n_blocks_total": len(rows),
        "n_blocks_nonempty": int(n_nonempty),
        "payload_total": int(payload_total),
        "header_total": int(hdr_total),
        "full_bytes": int(full_bytes),
        "check_used_eq_full": bool(recon_ok),
        "used_all": int(used),
        "hdr_share": round(hdr_total / max(full_bytes, 1), 6),
    }
    frames.append(fr)
    print(f"帧 {i}: N_src={N} 非空 {n_nonempty} full_bytes={full_bytes:,} B "
          f"({full_bytes/1024:.1f} KiB) 头部占比 {fr['hdr_share']:.4%} 对账={'OK' if recon_ok else 'FAIL'}")

with open(os.path.join(ART, "frames.json"), "w", encoding="utf-8") as f:
    json.dump({"frames": frames, "model_dir": MODEL,
               "agent_order": agent_order, "ego_type": ego_type}, f, ensure_ascii=False, indent=2)

if frames:
    fb = sorted(fr["full_bytes"] for fr in frames)
    n = len(fb)

    def pct(q):
        # 线性插值（numpy 默认 method='linear'）
        return float(np.percentile(fb, q * 100))

    print(f"\n=== full_bytes 分布（{n} 帧）===")
    print(f"  原始值: {[f'{v:,}' for v in fb]}")
    print(f"  中位 {np.median(fb):,.0f} B｜p10 {pct(0.1):,.0f} B｜p90 {pct(0.9):,.0f} B")
    print(f"  最小 {min(fb):,} B｜最大 {max(fb):,} B｜极差 {max(fb)-min(fb):,} B "
          f"（{100*(max(fb)-min(fb))/max(min(fb),1):.1f}% of min）")
    print(f"  对账全通过: {all(fr['check_used_eq_full'] for fr in frames)}")
print(f"\n已写 {ART}")

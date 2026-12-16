# -*- coding: utf-8 -*-
"""0.9.0 把 src_valid 接到账本的 arrived 字段（端到端）。

背景：
  0.8.1 的注意力掩码用「手工构造」的 src_valid，只证明了实现正确，没接到真实账本。
  GPT 明确要求：src_valid 必须由「融合截止时实际可用」的 arrived 生成，不能用 sent。

设计（逐源粒度，与块级账本一致）：
  账本是块级的（每源 75 块），掩码是源级的。
  源级有效 = 「该源在截止时刻至少到达了一块」。
  定义：src_valid[s] = any(arrived == 1 for rows where src_idx == s)，ego 恒 True。

  这是最保守也最诚实的定义：只到 1 块的源保留（部分信息），一块没到的源彻底移除。
  另给一个更严的定义作对照：src_valid[s] = (该源到达字节占比 >= 0.5)，代表「多数到达」。

验证：
  V1 全传（p=1.00）时，所有源都应 valid -> 与「无掩码」逐位相同
  V2 p=0.25 时，逐源有效性与账本 arrived 一致（打印对照表）
  V3 sent 与 arrived 在本轮恒相等（无丢包模型）-> 用 sent 或 arrived 结果相同
  V4 端到端 AP：p=1.00 应等于 B3 的全传值 0.2168（47 帧）；本轮先跑 6 帧确认管线通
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
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

from b3_core import build_ledger, reconstruct, select_blocks  # noqa: E402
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

MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
NFRAMES = int(os.environ.get("NFRAMES", "6"))
TIERS = [float(x) for x in os.environ.get("TIERS_CSV", "0.25,1.00").split(",")]
THRS = [0.30, 0.50, 0.70]
OUT = os.path.join(os.path.dirname(_HERE), "artifacts", "b4_arrived_wiring.json")

CUR = {"rows": None, "capture": False, "x": None, "valid": None}

# ---------- 注意力掩码（同 0.8.1，只掩 key 列）----------
_orig_sdpa = W.ScaledDotProductAttention.forward if hasattr(W, "ScaledDotProductAttention") else None
from opencood.models.where2comm_modules.where2comm_fuse import (  # noqa: E402
    ScaledDotProductAttention, AttentionFusion,
)


def _sdpa_masked(self, query, key, value, src_valid=None):
    score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim
    if src_valid is not None:
        v = torch.as_tensor(src_valid, dtype=torch.bool, device=score.device)
        score = score.masked_fill(~v[None, None, :], float("-inf"))
    return torch.bmm(F.softmax(score, -1), value)


def _af_masked(self, x, src_valid=None):
    cav_num, C, H, Wd = x.shape
    x = x.view(cav_num, C, -1).permute(2, 0, 1)
    ctx = self.att(x, x, x, src_valid=src_valid)
    return ctx.permute(1, 2, 0).view(cav_num, C, H, Wd)[0]


ScaledDotProductAttention.forward = _sdpa_masked
AttentionFusion.forward = _af_masked

_fuse = W.Where2comm.forward


def _patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
    if CUR["capture"]:
        CUR["x"] = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)
    if CUR["rows"] is None:
        return _fuse(self, x, psm_single, record_len, pairwise_t_matrix, backbone)

    # 按 arrived 重建特征
    xr = reconstruct(x, CUR["rows"], sent_only=True)
    sv = CUR["valid"]
    if sv is None:
        return _fuse(self, xr, psm_single, record_len, pairwise_t_matrix, backbone)
    if len(sv) != xr.shape[0]:
        raise RuntimeError(f"src_valid {len(sv)} != 源数 {xr.shape[0]}")

    # 带掩码地走一遍 multi_scale 融合（与 0.8.1 的 _w2c_masked 同构）
    if not self.multi_scale:
        raise RuntimeError("本补丁只覆盖 multi_scale 分支")
    _, C, H, Wd = xr.shape
    B = pairwise_t_matrix.shape[0]
    ups = []
    communication_rates = None
    cur = xr
    for i in range(self.num_levels):
        cur = backbone.blocks[i](cur)
        if i == 0 and not self.fully:
            bcm = self.regroup(psm_single, record_len)
            communication_masks, communication_rates = self.naive_communication(bcm, B)
            if cur.shape[-1] != communication_masks.shape[-1]:
                communication_masks = F.interpolate(
                    communication_masks, size=(cur.shape[-2], cur.shape[-1]),
                    mode="bilinear", align_corners=False)
            cur = cur * communication_masks
        bnf = self.regroup(cur, record_len)
        fused = []
        for b in range(B):
            nf = bnf[b]
            if len(sv) != nf.shape[0]:
                raise RuntimeError(f"src_valid {len(sv)} != 组内源数 {nf.shape[0]}")
            fused.append(self.fuse_modules[i](nf, src_valid=sv))
        x_fuse_i = torch.stack(fused)
        ups.append(backbone.deblocks[i](x_fuse_i) if len(backbone.deblocks) > 0 else x_fuse_i)
    x_fuse = torch.cat(ups, dim=1) if len(ups) > 1 else ups[0]
    if len(backbone.deblocks) > self.num_levels:
        x_fuse = backbone.deblocks[-1](x_fuse)
    return x_fuse, communication_rates


W.Where2comm.forward = _patched


def valid_from_arrived(rows, n_src, mode="any"):
    """由账本 arrived 派生源级有效性。ego 恒 True。"""
    v = [False] * n_src
    for s in range(n_src):
        rs = [r for r in rows if r["src_idx"] == s]
        if not rs:
            continue
        if rs[0]["is_ego"]:
            v[s] = True
            continue
        if mode == "any":
            v[s] = any(r["arrived"] == 1 and r["is_empty"] == 0 for r in rs)
        else:  # majority
            tot = sum(r["billed_bytes"] for r in rs if r["is_empty"] == 0)
            got = sum(r["billed_bytes"] for r in rs if r["arrived"] == 1)
            v[s] = bool(tot > 0 and got / tot >= 0.5)
    return v


with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

agent_order = getattr(ds, "agent_order", ["vehicle", "rsu", "drone"])
ego_type = hypes.get("model", {}).get("args", {}).get("ego_type", "vehicle")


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


# 每个 (档位, 有效性模式) 独立统计
STAT = {}
for p in TIERS:
    for m in ("any", "majority", "none"):
        STAT[(f"{p:.2f}", m)] = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THRS}

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

res = {"n_frames": 0, "tiers": {}, "per_frame": []}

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
    rows, full_bytes, n_nonempty = build_ledger(x, meta, frame_id)

    fr = {"frame": frame_id, "N_src": N, "full_bytes": full_bytes}
    for p in TIERS:
        key = f"{p:.2f}"
        budget = 0 if p == 0 else int(np.floor(p * full_bytes))
        rr = [dict(r) for r in rows]
        for r in rr:
            r["sent"] = 0
            r["arrived"] = 0
        used = 0 if p == 0 else select_blocks(rr, budget)

        v_any = valid_from_arrived(rr, N, "any")
        v_maj = valid_from_arrived(rr, N, "majority")
        v_none = [True] * N

        # sent vs arrived 一致性检查
        same = all(r["sent"] == r["arrived"] for r in rr)
        fr[key] = {"used": used, "budget": budget,
                   "valid_any": [int(b) for b in v_any],
                   "valid_majority": [int(b) for b in v_maj],
                   "n_valid_any": int(sum(v_any)), "n_valid_majority": int(sum(v_maj)),
                   "sent_eq_arrived": bool(same)}

        for mode, v in (("any", v_any), ("majority", v_maj), ("none", v_none)):
            CUR["rows"] = rr
            CUR["valid"] = None if mode == "none" else v
            with torch.no_grad():
                out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
            CUR["rows"] = None
            CUR["valid"] = None
            pb, ps_, pl, gb, gcl, _ = out
            st = STAT[(key, mode)]
            if gb is not None and len(gb) > 0:
                if pb is None or len(pb) == 0:
                    for t in THRS:
                        st[t]["gt"] += len(gb)
                else:
                    for t in THRS:
                        EV.caluclate_tp_fp(pb, ps_, gb, st, t)

    res["per_frame"].append(fr)
    res["n_frames"] += 1
    print(f"帧{i:>2} N={N:>2} full={full_bytes:,}B  "
          + "  ".join(f"{k}:valid_any={fr[k]['n_valid_any']}/{N},maj={fr[k]['n_valid_majority']},"
                      f"sent==arrived={fr[k]['sent_eq_arrived']}" for k in fr if k not in ("frame", "N_src", "full_bytes")),
          flush=True)

print("\n" + "=" * 70)
for p in TIERS:
    key = f"{p:.2f}"
    res["tiers"][key] = {}
    for mode in ("any", "majority", "none"):
        aps = {}
        for t in THRS:
            ap, _, _ = EV.calculate_ap(STAT[(key, mode)], t, False)
            aps[f"ap@{t:.1f}"] = round(float(ap), 6)
        res["tiers"][key][mode] = aps
        print(f"{key} 有效性={mode:>8}: AP@0.3={aps['ap@0.3']:.4f}  AP@0.5={aps['ap@0.5']:.4f}  "
              f"AP@0.7={aps['ap@0.7']:.4f}")

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
print("\n=== 判据 ===")
p1 = res["tiers"].get("1.00", {})
if p1:
    d = abs(p1["any"]["ap@0.5"] - p1["none"]["ap@0.5"])
    print(f"V1 全传时 any 与 none 应相同: 差={d:.6f}  {'PASS' if d < 1e-9 else 'FAIL'}")

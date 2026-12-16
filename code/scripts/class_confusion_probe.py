# -*- coding: utf-8 -*-
"""0.3.0 类别映射混淆矩阵：对每个预测框，找 BEV IoU 最大的 GT，记录 (pred_label, gt_label) 对。

判据（跑前写死）：
  - 若存在一一对应（每个 pred 类主要落到唯一一个 gt 类，且偏移恒定），映射确立；
  - 若呈乱散分布，则映射无法从数据反推，标「未核实」，不许硬套偏移。

同时输出：对每个 (pred_label, gt_label) 组合的框数、平均 IoU。
只统计 IoU≥0.5 的可靠匹配对，另报 IoU≥0.1 的宽松版。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import json
import os
import sys
import types
from collections import Counter, defaultdict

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
import opencood.pcdet_utils.roiaware_pool3d as _rp  # noqa
_rp.roiaware_pool3d_cuda = types.ModuleType("x")

import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (  # noqa: E402
    IntermediateFusionDatasetAirv2x as _IFD,
)
from opencood.tools import train_utils, inference_utils  # noqa: E402
from opencood.utils import common_utils  # noqa: E402

_o = _IFD.post_process


def _pp(self, *a, **k):
    out = _o(self, *a, **k)
    if isinstance(out, tuple) and len(out) == 7:
        pb, ps, pl, _b, gb, gcl, gtl = out
        return pb, ps, pl, gb, gcl, gtl
    return out


_IFD.post_process = _pp

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
N = int(os.environ.get("NFRAMES", "6"))

with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)
ds = build_dataset(hypes, visualize=False, train=False)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()

dl = DataLoader(ds, batch_size=1, num_workers=0,
                collate_fn=ds.collate_batch_test, shuffle=False)

pairs_tight = Counter()   # (pred, gt) at IoU>=0.5
pairs_loose = Counter()   # (pred, gt) at IoU>=0.1
iou_acc = defaultdict(list)
detail = []

for i, batch in enumerate(dl):
    if i >= N:
        break
    with torch.no_grad():
        out = inference_utils.inference_intermediate_fusion_airv2x(batch, model, ds)
    pb, ps, pl, gb, gcl, _ = out
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0:
        detail.append({"frame": i, "note": "空"})
        continue
    P = common_utils.torch_tensor_to_numpy(pb)
    G = common_utils.torch_tensor_to_numpy(gb)
    PL = np.asarray(pl.detach().cpu().numpy() if hasattr(pl, "detach") else pl).ravel()
    GL = np.asarray(gcl).ravel()
    dp = list(common_utils.convert_format(P))
    gp = list(common_utils.convert_format(G))
    M = np.zeros((len(P), len(G)))
    for a in range(len(P)):
        for b in range(len(G)):
            M[a, b] = float(common_utils.compute_iou(dp[a], [gp[b]])[0])
    for a in range(len(P)):
        b = int(np.argmax(M[a]))
        iou = float(M[a, b])
        pc = int(PL[a]) if a < len(PL) else -1
        gc = int(GL[b]) if b < len(GL) else -1
        iou_acc[(pc, gc)].append(iou)
        if iou >= 0.5:
            pairs_tight[(pc, gc)] += 1
        if iou >= 0.1:
            pairs_loose[(pc, gc)] += 1
        detail.append({"frame": i, "pred_class": pc, "gt_class": gc,
                       "iou": round(iou, 4), "score": round(float(ps[a]), 4)})

print("=== 混淆矩阵（IoU≥0.5，可靠匹配）===")
print("pred/gt".ljust(10) + "".join(f"{g:>8}" for g in sorted({k[1] for k in pairs_tight} or {0})))
gts = sorted({k[1] for k in pairs_tight})
pcs = sorted({k[0] for k in pairs_tight})
for p in pcs:
    row = "".join(f"{pairs_tight.get((p, g), 0):>8}" for g in gts)
    print(f"pred {p:<5}{row}")

print("\n=== 混淆矩阵（IoU≥0.1，宽松）===")
gts2 = sorted({k[1] for k in pairs_loose})
pcs2 = sorted({k[0] for k in pairs_loose})
print("pred/gt".ljust(10) + "".join(f"{g:>8}" for g in gts2))
for p in pcs2:
    row = "".join(f"{pairs_loose.get((p, g), 0):>8}" for g in gts2)
    print(f"pred {p:<5}{row}")

print("\n=== 每个 (pred, gt) 对的平均 IoU ===")
for k in sorted(iou_acc):
    v = iou_acc[k]
    print(f"  pred {k[0]} ↔ gt {k[1]}: n={len(v)}, 平均 IoU={np.mean(v):.3f}, max={np.max(v):.3f}")

# 判定
print("\n=== 映射判定 ===")
mapping = {}
ok = True
for p in pcs:
    cand = {g: pairs_tight[(p, g)] for g in gts if pairs_tight.get((p, g), 0) > 0}
    if not cand:
        continue
    best = max(cand, key=cand.get)
    tot = sum(cand.values())
    purity = cand[best] / tot
    mapping[p] = {"best_gt": best, "purity": round(purity, 3), "counts": cand}
    print(f"  pred {p} -> gt {best}（纯度 {purity:.0%}，样本 {tot}）")
    if purity < 0.8:
        ok = False

print(f"\n映射{'可确立' if ok and mapping else '不可确立（标未核实）'}")
if mapping:
    offs = {p: v["best_gt"] - p for p, v in mapping.items()}
    print(f"偏移量（gt - pred）：{offs}")
    print(f"偏移是否恒定：{'是' if len(set(offs.values())) == 1 else '否'}")

rep = {
    "model_dir": MODEL,
    "pairs_iou50": {f"{p}_{g}": n for (p, g), n in sorted(pairs_tight.items())},
    "pairs_iou10": {f"{p}_{g}": n for (p, g), n in sorted(pairs_loose.items())},
    "mapping": {str(k): v for k, v in mapping.items()},
    "mapping_established": bool(ok and mapping),
    "offsets": {str(p): v["best_gt"] - p for p, v in mapping.items()} if mapping else {},
    "detail": detail,
}
with open("/mnt/d/shen/PKU/PIJWM/code/artifacts/class_confusion.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print("\n已写 class_confusion.json")

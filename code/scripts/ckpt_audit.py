# -*- coding: utf-8 -*-
"""0.3.2 checkpoint 核查：分类头权重是否完整加载 + 训练配置类别信息。

GPT 要求：先排除「我用法有问题」，再谈 checkpoint 好坏。
本脚本查三件事：
  1) checkpoint 里有哪些 key，模型里有哪些 key，缺哪些（strict=False 会静默漏载）
  2) 分类头（psm / cls）相关参数是否在 checkpoint 里且形状一致
  3) 训练配置里与类别有关的项（num_class、anchor、order、class_names 若有）
只读，不改权重。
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
from opencood.tools import train_utils  # noqa: E402

MODEL = os.environ.get("MODEL_DIR", "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg")
OUT = "/mnt/d/shen/PKU/PIJWM/code/artifacts/ckpt_audit.json"

# ---------- 1) 配置里的类别相关信息 ----------
with open(os.path.join(MODEL, "config.yaml"), encoding="utf-8") as f:
    hypes = yaml.load(f, Loader=yaml.UnsafeLoader)


def walk(d, path=""):
    """把配置里所有含 class / anchor / order 的键值摘出来。"""
    hits = []
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else k
            if any(s in str(k).lower() for s in ("class", "anchor", "order", "score_thresh", "obj_thresh")):
                if not isinstance(v, (dict, list)):
                    hits.append((p, v))
                elif isinstance(v, list) and len(v) <= 12:
                    hits.append((p, f"list(len={len(v)}) {v}"))
            hits += walk(v, p)
    elif isinstance(d, list):
        for i, v in enumerate(d[:5]):
            hits += walk(v, f"{path}[{i}]")
    return hits


print("=== 配置里与类别/锚点有关的项 ===")
cfg_hits = walk(hypes)
for p, v in cfg_hits:
    print(f"  {p} = {v}")

# ---------- 2) checkpoint vs 模型 state_dict ----------
ckpt_files = [f for f in os.listdir(MODEL) if f.endswith(".pth")]
print(f"\n=== checkpoint 文件：{ckpt_files} ===")
ck = torch.load(os.path.join(MODEL, ckpt_files[0]), map_location="cpu")
print(f"顶层类型：{type(ck)}")
if isinstance(ck, dict):
    print(f"顶层键：{list(ck.keys())[:10]}")

sd = ck
for k in ("model", "state_dict", "model_state_dict"):
    if isinstance(ck, dict) and k in ck:
        sd = ck[k]
        print(f"取子字典 '{k}'")
        break

keys = list(sd.keys())
print(f"权重条目数：{len(keys)}")

# 分类头相关
cls_keys = [k for k in keys if any(s in k.lower() for s in ("psm", "cls", "class", "head"))]
print(f"\n=== 分类头相关权重（{len(cls_keys)} 条）===")
for k in cls_keys:
    print(f"  {k}: {tuple(sd[k].shape)}")

# ---------- 3) 与模型实际结构比对 ----------
model = train_utils.create_model(hypes)
mkeys = set(model.state_dict().keys())
ckeys = set(sd.keys())
missing = sorted(mkeys - ckeys)
unexpected = sorted(ckeys - mkeys)

print(f"\n=== 加载完整性 ===")
print(f"模型参数条目：{len(mkeys)}｜checkpoint 条目：{len(ckeys)}")
print(f"模型有、checkpoint 缺（会被随机初始化！）：{len(missing)} 条")
for k in missing[:30]:
    print(f"    [MISSING] {k}")
print(f"checkpoint 有、模型无：{len(unexpected)} 条")
for k in unexpected[:10]:
    print(f"    [EXTRA] {k}")

# 形状不一致
shape_bad = []
for k in sorted(mkeys & ckeys):
    if tuple(model.state_dict()[k].shape) != tuple(sd[k].shape):
        shape_bad.append((k, tuple(model.state_dict()[k].shape), tuple(sd[k].shape)))
print(f"形状不一致：{len(shape_bad)} 条")
for k, a, b in shape_bad[:10]:
    print(f"    {k}: 模型{a} vs ckpt{b}")

# 是否真的静默加载（strict=False 会漏）
print(f"\n=== 实际加载行为 ===")
model2 = train_utils.create_model(hypes)
try:
    model2.load_state_dict(sd, strict=True)
    print("strict=True 加载成功 → 完全匹配，无漏载")
    strict_ok = True
except Exception as e:
    print(f"strict=True 失败：{str(e)[:300]}")
    strict_ok = False

rep = {
    "model_dir": MODEL,
    "ckpt_file": ckpt_files,
    "cfg_class_related": {p: str(v) for p, v in cfg_hits},
    "n_ckpt_entries": len(ckeys),
    "n_model_entries": len(mkeys),
    "missing_in_ckpt": missing,
    "extra_in_ckpt": unexpected[:50],
    "shape_mismatch": [{"key": k, "model": a, "ckpt": b} for k, a, b in shape_bad],
    "strict_load_ok": strict_ok,
    "cls_head_keys": {k: list(sd[k].shape) for k in cls_keys},
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")

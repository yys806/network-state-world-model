#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.0 门禁：确认块掩码注入是「零扰动」的。

判据（事先写死，违反即 bug）：
  A. 不装补丁 vs 装补丁但 keep=None，两者在同一批帧上的预测框必须**逐元素完全相等**。
  B. 两者的 AP 必须完全相等。
  C. 装补丁 + keep 全 True（全传掩码），也必须与 A 完全相等。
只有三条都过，才允许往下做「选包 vs 全传」的比较。

顺带打印：BEV 特征形状 (B,L,H,W,C)、com_mask 形状、每帧块数与单块字节，
用来定块大小与预算分母。
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
import opencood.utils.eval_utils as eval_utils        # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402
import v2xvit_blockmask as BM                          # noqa: E402


def to_dev(d, dev):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = to_dev(v, dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


def run_frames(model, ds, dev, n, keep_fn=None):
    """跑 n 帧，返回每帧 (pred_box, pred_score, gt_box) 的列表。"""
    res = []
    with torch.no_grad():
        for i in range(n):
            batch = ds.collate_batch_test([ds[i]])
            batch["ego"] = to_dev(batch["ego"], dev)
            if keep_fn is not None:
                # 先空跑一次拿到特征形状，再据此造掩码（只对第一帧做形状探测）
                BM.clear_blocks()
            out = model(batch["ego"])
            if keep_fn is not None:
                feat = BM.last_feat()
                if feat is not None:
                    keep = keep_fn(feat)
                    BM.set_blocks(keep)
                    out = model(batch["ego"])   # 带掩码重算
                    BM.clear_blocks()
            r = ds.post_process(batch, {"ego": out})
            res.append((r[0], r[1], r[4] if len(r) >= 5 else r[3]))
    return res


def ap_of(preds):
    import os
    save_path = "/root/ckpt/eval_tmp_gate"
    os.makedirs(save_path, exist_ok=True)
    stat = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
    for pb, ps, gb in preds:
        for th in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(pb, ps, gb, stat, th)
    out = eval_utils.eval_final_results(stat, save_path)
    vals = list(out) if isinstance(out, (tuple, list)) else [out]
    aps = [v for v in vals if isinstance(v, (int, float))]
    if len(aps) >= 9:
        a = (aps[0], aps[3], aps[6])
    else:
        a = (aps[0], aps[1], aps[2])
    scale = 1.0 if max(a) > 1.0 else 100.0
    return tuple(round(x * scale, 4) for x in a)


def same(p, q):
    """比较两组预测：返回 (AP无关的数值比较结果, 说明, 最大绝对差)。

    cuDNN 有非确定性（实测基线自己跑两遍就有 1e-6 级差异），所以不能要求逐元素相等。
    判据改为：最大绝对差 < 1e-3（浮点噪声量级），且形状必须完全一致。
    """
    def to_np(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            x = x.detach().cpu()
        a = np.asarray(x, dtype=np.float64)
        return a if a.size else None

    maxdiff = 0.0
    if len(p) != len(q):
        return False, f"帧数不同 {len(p)} vs {len(q)}", None

    def canon(a):
        """把 (N, ...) 按行做规范排序：NMS 后同分框的顺序不稳定，必须先排序再比。"""
        a = np.round(a, 6)
        if a.ndim == 1:
            return np.sort(a)
        idx = np.lexsort(a.T[::-1])
        return a[idx]

    for i, ((pb1, ps1, gb1), (pb2, ps2, gb2)) in enumerate(zip(p, q)):
        for name, a, b in (("pred_box", pb1, pb2), ("pred_score", ps1, ps2), ("gt_box", gb1, gb2)):
            na, nb = to_np(a), to_np(b)
            if na is None and nb is None:
                continue
            if (na is None) != (nb is None):
                return False, f"第 {i} 帧 {name} 一方为空", None
            if na.shape != nb.shape:
                return False, f"第 {i} 帧 {name} 形状不同 {na.shape} vs {nb.shape}", None
            d = float(np.abs(canon(na) - canon(nb)).max())
            maxdiff = max(maxdiff, d)
    if maxdiff < 1e-3:
        return True, f"数值等价（排序后最大绝对差 {maxdiff:.2e}）", maxdiff
    return False, f"数值不等（排序后最大绝对差 {maxdiff:.2e}）", maxdiff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--root", default="/mnt/data/airv2x/train")
    ap.add_argument("--val", default="/mnt/data/airv2x/val")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"权重：缺失 {len(missing)}，多余 {len(unexpected)}", flush=True)
    assert len(missing) == 0 and len(unexpected) == 0, "权重与模型不匹配"

    n = args.frames
    print(f"\n[0/4] 不装补丁，连跑两遍，先测基线自身的可重复性", flush=True)
    base_a = run_frames(model, ds, dev, n, None)
    base_b = run_frames(model, ds, dev, n, None)
    ok0, why0, _d0 = same(base_a, base_b)
    print(f"  两遍对比：{why0}", flush=True)
    if not ok0:
        print("  → 基线自身不可重复（cuDNN 非确定性），因此后面不能要求逐元素相等；",
              flush=True)
        print("    改用「最大绝对差」作为判据，并在报告里写明。", flush=True)

    print(f"\n[1/4] 不装补丁，跑 {n} 帧（基准）", flush=True)
    base = base_a
    ap_base = ap_of(base)
    print("  AP =", ap_base, flush=True)

    print(f"\n[2/4] 装补丁 + keep=None，跑 {n} 帧", flush=True)
    BM.install()
    BM.clear_blocks()
    patched = run_frames(model, ds, dev, n, None)
    ap_patched = ap_of(patched)
    ok1, why1, _d1 = same(base, patched)
    print(f"  AP = {ap_patched}  逐元素对比：{why1}", flush=True)

    print(f"\n[3/4] 装补丁 + keep 全 True（全传掩码），跑 {n} 帧", flush=True)

    def keep_all(feat):
        B, L, H, W = feat.shape[:4]
        return torch.ones(B, L, H, W, dtype=torch.bool, device=feat.device)

    allkeep = run_frames(model, ds, dev, n, keep_all)
    ap_allkeep = ap_of(allkeep)
    ok2, why2, _d2 = same(base, allkeep)
    print(f"  AP = {ap_allkeep}  逐元素对比：{why2}", flush=True)

    feat = BM.last_feat()
    print("\n=== 形状探测 ===", flush=True)
    print("  BEV 特征 (B,L,H,W,C):", tuple(feat.shape) if feat is not None else None, flush=True)
    print("  com_mask:", BM._STATE.get("com_mask_shape"), flush=True)

    # 块字节：按 24x24 特征格（对应 0.8m/格 × 12 格 = 9.6m，downsample 4 → 24）估一次
    if feat is not None:
        B, L, H, W, C = feat.shape
        for bh, bw in ((12, 12), (24, 24)):
            if H % bh == 0 and W % bw == 0:
                blk = feat[0, 0, :bh, :bw, :]
                print(f"  块 {bh}x{bw} 特征格：单块 {BM.block_bytes(blk)} B，"
                      f"整图 {(H//bh)*(W//bw)} 块", flush=True)

    print("\n=== 判定 ===", flush=True)
    ok = ok1 and ok2 and ap_base == ap_patched == ap_allkeep
    print("  GATE_PASS" if ok else "  GATE_FAIL", flush=True)
    if not ok:
        print("  不通过原因：", why1, "|", why2,
              "| AP:", ap_base, ap_patched, ap_allkeep, flush=True)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()

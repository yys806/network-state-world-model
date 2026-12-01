#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 逐块字节探针 v3.1（2026-11-28 夜间）

修掉旧探针（probe_bytes.py）两个错：
  1. 【分母错位】旧版把 N 帧的 recs 合并后 sum()，却用单帧的 total 当分母，
     "full_frame_MB" 实际是 N 帧总和，3 帧时虚高 3 倍。
  2. 【只给中位数】用 budget/median 估算"能装几块"，在 62 B ~ 9479 B 跨两个数量级
     的分布上完全失真。必须逐块落盘、按背包算。

v3.1 相对初版的三处关键改动（Gemini 会诊第二轮指出，防返工）：
  A. 【必须连续帧】不再 stride 抽样，改为从 --start 起取连续 N 帧。
     不连续就算不了帧间残差，残差那条线会整条白做。
  B. 【帧间原始差值】对同位置块记 raw_diff_bytes / raw_diff_energy / raw_diff_nnz，
     作为"无运动补偿残差"的基线。运动补偿对齐等坐标系核死后再加。
  C. 【补字段】整数 nnz、max_abs（量化要用）、agent_type（车 vs 无人机分开看）。

块内是否有真值框中心不在本脚本做——坐标系没核死，明天用真值文件离线投影即可，
不需要重跑特征提取。

输出：
  --out   汇总 JSON
  --dump  逐块 JSONL（后续换任何预算/策略都能离线重算，不用重跑模型）
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
import v2xvit_blockmask as BM                                     # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def comp_bytes_int8(t):
    """INT8 + zlib，4 字节头（存 scale）。全零块只给 4 字节。"""
    if t.numel() == 0:
        return 0
    amax = float(t.abs().max())
    if amax == 0.0:
        return 4
    scale = max(amax / 127.0, 1e-8)
    q = (t / scale).round().clamp(-127, 127).to(torch.int8)
    return len(zlib.compress(q.contiguous().cpu().numpy().tobytes(), 6)) + 4


def agent_types(raw):
    """尽力从原始样本取 agent 类型；取不到返回空列表。"""
    try:
        ego = raw.get("ego", {}) if isinstance(raw, dict) else {}
        for key in ("agent_type", "agent_types", "cav_types"):
            if key in ego:
                v = ego[key]
                return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
    except Exception:                                          # noqa: BLE001
        pass
    return []


def measure(x, prev_x, cells, frame_idx, side_m_per_cell, atypes):
    """x: (L,H,W,C)；prev_x 同形状或 None。返回本帧逐块记录。"""
    L, H, W, C = x.shape
    nb_h = (H + cells - 1) // cells
    nb_w = (W + cells - 1) // cells
    rows = []
    for l in range(L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = x[l, h0:h1, w0:w1, :]
                if blk.numel() == 0:
                    continue
                nnz = int((blk != 0).sum().item())
                rec = {
                    "frame": frame_idx, "src": l,
                    "agent_type": atypes[l] if l < len(atypes) else "",
                    "bh": bh, "bw": bw,
                    "bytes": comp_bytes_int8(blk),
                    "energy": round(float(blk.abs().mean()), 8),
                    "max_abs": round(float(blk.abs().max()), 6),
                    "nnz": nnz,
                    "nnz_ratio": round(nnz / blk.numel(), 5),
                }
                if prev_x is not None and l < prev_x.shape[0]:
                    pb = prev_x[l, h0:h1, w0:w1, :]
                    if pb.shape == blk.shape:
                        d = blk - pb
                        rec["raw_diff_bytes"] = comp_bytes_int8(d)
                        rec["raw_diff_energy"] = round(float(d.abs().mean()), 8)
                        rec["raw_diff_nnz"] = int((d != 0).sum().item())
                rows.append(rec)
    return {"nb_h": nb_h, "nb_w": nb_w, "per_source": nb_h * nb_w,
            "n_sources": L, "rows": rows, "cells": cells,
            "side_m": round(cells * side_m_per_cell, 3)}


def greedy_take(rows, budget, key, reverse):
    """按 key 排序后贪心装满，返回 (装入数, 装入字节)。"""
    order = sorted(range(len(rows)), key=lambda i: rows[i][key], reverse=reverse)
    used, n = 0, 0
    for i in order:
        if used + rows[i]["bytes"] <= budget:
            used += rows[i]["bytes"]
            n += 1
    return n, used


def summarize_frame(m, budget):
    rows = m["rows"]
    if not rows:
        return None
    bs = np.array([r["bytes"] for r in rows], dtype=np.int64)
    remote = [r for r in rows if r["src"] != 0]          # ego=src0，远端=其余
    rbs = np.array([r["bytes"] for r in remote], dtype=np.int64)

    out = {
        "cells": m["cells"], "side_m": m["side_m"],
        "nb_h": m["nb_h"], "nb_w": m["nb_w"],
        "per_source": m["per_source"], "n_sources": m["n_sources"],
        "tokens_all": len(rows), "tokens_remote": len(remote),
        "bytes_frame_all": int(bs.sum()),
        "bytes_frame_remote": int(rbs.sum()),
    }
    if len(bs):
        out["pct_all"] = {f"p{q}": float(np.percentile(bs, q))
                          for q in (10, 25, 50, 75, 90, 95, 99)}
        out["pct_all"]["max"] = float(bs.max())
        out["pct_all"]["mean"] = round(float(bs.mean()), 2)
        out["empty_block_ratio"] = round(
            float((np.array([r["nnz"] for r in rows]) == 0).mean()), 4)

    # 帧间原始残差（仅连续帧才有）
    diffs = [r for r in rows if "raw_diff_bytes" in r]
    if diffs:
        db = np.array([r["raw_diff_bytes"] for r in diffs], dtype=np.int64)
        ob = np.array([r["bytes"] for r in diffs], dtype=np.int64)
        out["residual_raw"] = {
            "n_blocks": len(diffs),
            "orig_bytes_median": float(np.median(ob)),
            "diff_bytes_median": float(np.median(db)),
            "orig_bytes_sum": int(ob.sum()),
            "diff_bytes_sum": int(db.sum()),
            "raw_ratio": round(float(db.sum()) / max(1, int(ob.sum())), 4),
            "note": "无运动补偿的原始帧间差；ratio 越小残差越省",
        }

    if len(rbs):
        n1, _ = greedy_take(remote, budget, "bytes", False)    # 最便宜优先
        n2, _ = greedy_take(remote, budget, "bytes", True)     # 最贵优先
        n3, u3 = greedy_take(remote, budget, "energy", True)   # 高能量优先
        out["knapsack"] = {
            "budget_bytes": budget,
            "cheapest_take": n1, "cheapest_pct": round(n1 / len(remote) * 100, 2),
            "expensivest_take": n2, "expensivest_pct": round(n2 / len(remote) * 100, 2),
            "high_energy_take": n3, "high_energy_pct": round(n3 / len(remote) * 100, 2),
            "high_energy_used": u3,
            "note": "cheapest 能装最多但多是空块；high_energy 才是有信息块的真实可用量",
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--val", default="/root/airv2x/val")
    ap.add_argument("--train", default="/root/airv2x/val")
    ap.add_argument("--start", type=int, default=0, help="起始帧索引（从这里连续取）")
    ap.add_argument("--frames", type=int, default=20, help="连续帧数")
    ap.add_argument("--cells", default="12,24")
    ap.add_argument("--budget", type=int, default=180000)
    ap.add_argument("--out", default="/root/ckpt/probe_bytes3.json")
    ap.add_argument("--dump", default="/root/ckpt/probe_bytes3_rows.jsonl")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.train
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    cells_list = [int(x) for x in args.cells.split(",")]
    idxs = list(range(args.start, min(len(ds), args.start + args.frames)))
    print(f"数据集 {len(ds)} 帧；本次取**连续**帧 [{args.start}, {args.start + len(idxs)}) "
          f"共 {len(idxs)} 帧；块粒度 {cells_list}", flush=True)

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, collate_fn=lambda b: b[0])
    per_frame = []
    prev_feat = None
    dump_fh = open(args.dump, "w", encoding="utf-8")
    for i, raw in enumerate(loader):
        atypes = agent_types(raw)
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        with torch.no_grad():
            model(batch["ego"])
        feat = BM.last_feat()
        if feat is None:
            print(f"  [warn] 帧 {idxs[i]} 无特征，跳过", flush=True)
            continue
        x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
        print(f"  帧 {i+1}/{len(idxs)} idx={idxs[i]} x={tuple(x.shape)} "
              f"types={atypes[:3] if atypes else '?'}", flush=True)
        for cells in cells_list:
            m = measure(x, prev_feat, cells, i, 0.8, atypes)
            sf = summarize_frame(m, args.budget)
            if sf:
                sf["frame_idx"] = idxs[i]
                per_frame.append(sf)
            for r in m["rows"]:
                dump_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        prev_feat = x
        del batch, feat
        torch.cuda.empty_cache()
    dump_fh.close()

    out = {"frames": len(idxs), "idxs": idxs, "start": args.start,
           "feat_note": "已剔除末尾 3 维 prior_encoding",
           "bugfix": "单帧口径 + 连续帧 + 帧间原始差值",
           "by_cells": {}}
    for cells in cells_list:
        sub = [p for p in per_frame if p["cells"] == cells]
        if not sub:
            continue
        agg = {
            "cells": cells, "side_m": sub[0]["side_m"],
            "nb_h": sub[0]["nb_h"], "nb_w": sub[0]["nb_w"],
            "per_source": sub[0]["per_source"], "n_sources": sub[0]["n_sources"],
            "tokens_remote": sub[0]["tokens_remote"],
            "bytes_frame_remote_mean": round(float(np.mean([p["bytes_frame_remote"] for p in sub])), 1),
            "bytes_frame_remote_min": int(np.min([p["bytes_frame_remote"] for p in sub])),
            "bytes_frame_remote_max": int(np.max([p["bytes_frame_remote"] for p in sub])),
            "bytes_frame_all_mean": round(float(np.mean([p["bytes_frame_all"] for p in sub])), 1),
            "empty_block_ratio_mean": round(float(np.mean([p["empty_block_ratio"] for p in sub])), 4),
            "pct_all": sub[0]["pct_all"],
            "cheapest_take_mean": round(float(np.mean([p["knapsack"]["cheapest_take"] for p in sub])), 1),
            "cheapest_pct_mean": round(float(np.mean([p["knapsack"]["cheapest_pct"] for p in sub])), 2),
            "expensivest_take_mean": round(float(np.mean([p["knapsack"]["expensivest_take"] for p in sub])), 1),
            "high_energy_take_mean": round(float(np.mean([p["knapsack"]["high_energy_take"] for p in sub])), 1),
            "high_energy_pct_mean": round(float(np.mean([p["knapsack"]["high_energy_pct"] for p in sub])), 2),
            "per_frame": sub,
        }
        res = [p["residual_raw"] for p in sub if "residual_raw" in p]
        if res:
            agg["residual_raw"] = {
                "n_frames": len(res),
                "orig_bytes_sum_mean": round(float(np.mean([r["orig_bytes_sum"] for r in res])), 1),
                "diff_bytes_sum_mean": round(float(np.mean([r["diff_bytes_sum"] for r in res])), 1),
                "raw_ratio_mean": round(float(np.mean([r["raw_ratio"] for r in res])), 4),
            }
        out["by_cells"][f"{cells}cells"] = agg

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print("\n=== 关键结论 ===")
    for k, v in out["by_cells"].items():
        line = (f"{k}: 单帧远端 {v['bytes_frame_remote_mean']/1e6:.2f} MB | "
                f"空块 {v['empty_block_ratio_mean']*100:.1f}% | "
                f"预算 {args.budget} B → 最便宜 {v['cheapest_take_mean']:.0f} 块"
                f"({v['cheapest_pct_mean']:.1f}%)、高能量优先 "
                f"{v['high_energy_take_mean']:.0f} 块({v['high_energy_pct_mean']:.1f}%)")
        if "residual_raw" in v:
            line += f" | 帧间原始差 = 原字节的 {v['residual_raw']['raw_ratio_mean']*100:.1f}%"
        print(line)
    print(f"\n逐块明细: {args.dump}")
    print(f"汇总: {args.out}")


if __name__ == "__main__":
    main()

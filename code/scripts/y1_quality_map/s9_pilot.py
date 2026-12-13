# -*- coding: utf-8 -*-
"""S9 哨兵 + 主跑：块级候选集生成与打分（不训模型，只造数据）。

口径（2.1.1，研究者 2026-12-10 21:20 定）：
  τ=0.10、INT8、BLK=24；字节层 20/60/120 kB + 无约束；
  自车行恒全传且不计字节；每层 8 类候选；标签=帧内 soft F1（IoU≥0.5、score×IoU）。
复用：字节账 BM.block_bytes（同 p_s3r_typing），能量排序同 S7；
不同点：S7 用 τ=0.05 与每源 k 配额，本实验用 τ=0.10 与字节预算。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from shapely.geometry import Polygon

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

TAU = 0.10
BITS = 8
BLK = 24
LAYERS = {"20k": 20000, "60k": 60000, "120k": 120000, "inf": 10 ** 9}
KINDS = ("greedy", "nodup", "swap1", "swap2", "cross", "near", "smallk", "rand")
THS = (0.3, 0.5, 0.7)
OUT = "/home/ubuntu/ckpt/s9"


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


def type_rows(ego):
    nv, nr, nd = int(ego["num_veh"]), int(ego["num_rsu"]), int(ego["num_drone"])
    return {"V": list(range(1, nv)), "R": list(range(nv, nv + nr)), "D": list(range(nv + nr, nv + nr + nd))}


def poly(b):
    b = np.asarray(b).reshape(-1, 3)
    p = Polygon(b[:4, :2])
    return p if p.is_valid else p.convex_hull


def iou(a, b):
    i = a.intersection(b).area
    return 0.0 if i <= 0 else i / (a.area + b.area - i)


def match(det_boxes, det_score, gt, th):
    """返回 tp/fp 与软 F1（分数×IoU 计份量）。"""
    if det_boxes is None or len(det_boxes) == 0:
        return [], [], 0.0
    gp = [poly(g) for g in np.asarray(gt)]
    order = np.argsort(-np.asarray(det_score).reshape(-1))
    tp, fp, soft = [], [], 0.0
    for i in order:
        p = poly(det_boxes[i])
        if not gp:
            fp.append(1); tp.append(0); continue
        ious = [iou(p, g) for g in gp]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1)
            soft += float(np.asarray(det_score).reshape(-1)[i]) * ious[j]
            gp.pop(j)
    denom = len(gt) + float(np.asarray(det_score).reshape(-1).sum())
    f1 = 0.0 if denom <= 0 else 2 * soft / denom
    return tp, fp, f1


def pick(cands, budget, kind, rng):
    """按类构造一个候选块集合；cands = [(energy, bytes, r, bh, bw)] 已按能量降序。"""
    chosen, used, cells = [], 0, set()
    if kind == "smallk":
        budget = min(budget, 10 ** 9)
    for e, b, r, bh, bw in cands:
        if kind == "smallk" and len(chosen) >= 6:
            break
        if kind == "nodup" and (bh, bw) in cells:
            continue
        if used + b > budget:
            if kind == "rand":
                continue
            break
        chosen.append((e, b, r, bh, bw)); used += b; cells.add((bh, bw))
    return chosen, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sentinel", "main"), required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()
    os.makedirs(OUT, exist_ok=True)

    frames = [40, 44, 48, 52, 140, 144, 240, 244] if args.phase == "sentinel" else \
        [*range(40, 50), *range(140, 150), *range(240, 250), *range(340, 350)]
    rng = np.random.default_rng(20261210)
    rows_out = []
    t0 = time.time()
    nfwd = 0

    with torch.no_grad():
        for fi, idx in enumerate(frames):
            raw = ds[idx]
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            rl = int(ego["record_len"][0])
            tr = type_rows(raw["ego"])

            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            feat = BM.last_feat().detach()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
            nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK

            cands = []
            for r in range(1, rl):
                xf = feat[0, r, :, :, :-3]
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        t_ = xf[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK), :]
                        if t_.numel() == 0:
                            continue
                        cands.append((float(t_.abs().mean()), int(BM.block_bytes(t_, tau=TAU, bits=BITS)), r, bh, bw))
            cands.sort(key=lambda x: -x[0])
            src_of = {r: ("V" if r in tr["V"] else "R" if r in tr["R"] else "D") for r in range(1, rl)}

            for lname, budget in LAYERS.items():
                seen = set()
                for kind in KINDS:
                    if kind == "cross":
                        half = budget // 2
                        a, ua = pick([c for c in cands if src_of[c[2]] == "D"], half, "greedy", rng)
                        b, ub = pick([c for c in cands if src_of[c[2]] != "D"], half, "greedy", rng)
                        chosen, used = a + b, ua + ub
                    elif kind == "near":
                        base, ub = pick(cands, budget, "greedy", rng)
                        if base:
                            e0, b0 = base[0][0], base[0][1]
                            alt = [c for c in cands if c not in base and abs(c[1] - b0) <= max(1, b0 // 5) and c[0] < e0]
                            chosen = base[1:] + (alt[:1] or [])
                            used = sum(c[1] for c in chosen)
                        else:
                            chosen, used = [], 0
                    elif kind == "rand":
                        legal = [c for c in cands if c[1] <= budget]
                        if legal:
                            order = rng.permutation(len(legal))
                            chosen, used = [], 0
                            for j in order:
                                c = legal[j]
                                if used + c[1] > budget:
                                    continue
                                chosen.append(c); used += c[1]
                        else:
                            chosen, used = [], 0
                    else:
                        chosen, used = pick(cands, budget, kind, rng)

                    if kind in ("swap1", "swap2") and chosen:
                        n = 1 if kind == "swap1" else 2
                        for _ in range(n):
                            if not chosen:
                                break
                            rest = [c for c in cands if c not in chosen]
                            if not rest:
                                break
                            drop = min(chosen, key=lambda x: x[0])
                            chosen.remove(drop)
                            used -= drop[1]
                            for c in rest:
                                if used + c[1] <= budget:
                                    chosen.append(c); used += c[1]
                                    break

                    # 去重：同类候选可能退化成同一集合；重复则做一次最小变异，仍重复就跳过（不浪费前向）
                    sig = tuple(sorted((r, bh, bw) for _, _, r, bh, bw in chosen))
                    for _try in range(3):
                        if sig not in seen:
                            break
                        pool = [c for c in cands if (c[2], c[3], c[4]) not in set(sig)]
                        if not pool or not chosen:
                            break
                        drop = min(chosen, key=lambda x: x[0])
                        chosen = [c for c in chosen if c is not drop]
                        used -= drop[1]
                        for c in pool[:50]:
                            if used + c[1] <= budget:
                                chosen.append(c); used += c[1]
                                break
                        sig = tuple(sorted((r, bh, bw) for _, _, r, bh, bw in chosen))
                    if sig in seen:
                        # 仍重复 → 用随机合法子集兜底，保证每层拿到不同的候选
                        legal = [c for c in cands if c[1] <= budget]
                        for _r in range(20):
                            if not legal:
                                break
                            order = rng.permutation(len(legal))
                            cand2, u2 = [], 0
                            for j in order:
                                c = legal[j]
                                if u2 + c[1] > budget:
                                    continue
                                cand2.append(c); u2 += c[1]
                            sig2 = tuple(sorted((c[2], c[3], c[4]) for c in cand2))
                            if sig2 not in seen and sig2 != sig:
                                chosen, used, sig = cand2, u2, sig2
                                break
                    if sig in seen:
                        rows_out.append({"frame": int(idx), "layer": lname, "kind": kind, "dup": 1,
                                         "k": len(chosen), "bytes": int(used)})
                        continue
                    seen.add(sig)

                    km = np.zeros((L, H, W), np.float32)
                    km[0, :, :] = 1.0
                    for e, b, r, bh, bw in chosen:
                        km[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                    BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                    BM.set_quant(tau=TAU, bits=BITS)
                    BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
                    o = model(ego)
                    BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                    res = ds.post_process(batch, {"ego": o})
                    gtf = res[4] if len(res) >= 5 else res[3]
                    nfwd += 1
                    gt = np.asarray(gtf.cpu() if hasattr(gtf, "cpu") else gtf)
                    row = {"frame": int(idx), "layer": lname, "kind": kind, "k": len(chosen),
                           "bytes": int(used), "gt": int(len(gt)),
                           "slots": [[src_of[r], int(r), int(bh), int(bw), round(e, 6), int(b)]
                                     for e, b, r, bh, bw in chosen]}
                    for th in THS:
                        tp, fp, f1 = match(res[0].cpu().numpy() if res[0] is not None else None,
                                           res[1].cpu().numpy() if res[1] is not None else None, gt, th)
                        row[f"tp{int(th*100)}"] = int(sum(tp)); row[f"fp{int(th*100)}"] = int(sum(fp))
                        if th == 0.5:
                            row["soft_f1"] = round(f1, 5)
                    rows_out.append(row)
            print(f"[{fi+1}/{len(frames)}] frame {idx} fwd={nfwd} {time.time()-t0:.0f}s", flush=True)

    path = os.path.join(OUT, f"{args.phase}_{args.tag or 'run'}.json")
    meta = {"phase": args.phase, "tau": TAU, "bits": BITS, "block": BLK, "layers": LAYERS,
            "kinds": list(KINDS), "frames": frames, "forwards": nfwd, "rows": len(rows_out)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows_out}, f, ensure_ascii=False)
    print("写出", path, "行数", len(rows_out), flush=True)

    # 每帧每层: oracle 与 greedy 的差
    print("\n=== 每层 oracle − greedy（soft F1）===", flush=True)
    for lname in LAYERS:
        gaps = []
        for fr in frames:
            g = [r for r in rows_out if r["frame"] == fr and r["layer"] == lname]
            if not g:
                continue
            base = [r for r in g if r.get("kind") == "greedy"]
            if not base:
                continue
            gg = [x for x in g if "soft_f1" in x]
            bb = [x for x in gg if x["kind"] == "greedy"]
            if not bb:
                continue
            gaps.append(max(x["soft_f1"] for x in gg) - bb[0]["soft_f1"])
        if gaps:
            print(f"  {lname:<5} n={len(gaps)} mean={np.mean(gaps):+.4f} max={np.max(gaps):+.4f} "
                  f"zero_frac={np.mean([g <= 1e-9 for g in gaps]):.2f}", flush=True)


if __name__ == "__main__":
    main()

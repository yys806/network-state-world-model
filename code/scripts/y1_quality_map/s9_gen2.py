# -*- coding: utf-8 -*-
"""S9 候选生成 v2：字节全实算、严格预算门、行末强校验、每 20 帧存档。

与旧版（s9_fast.py）唯一差别是**字节账**：
  - 每个块都调 BM.block_bytes 真实计算，绝不占位；
  - pick() 的预算判断直接用真实字节，填满即停；
  - 行末校验 used <= cap 且 slots 字节和 == used，任一不过 → 该候选作废并计数；
  - 作废数 > 0 时退出码 2（不许当成功）。

用法：
  python s9_gen2.py --phase sentinel --frames 5      # 哨兵
  python s9_gen2.py --phase run --frames 200 --start 40 --tag m200v2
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
import opencood.models.airv2x_v2xvit as AV  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

TAU, BITS, BLK = 0.10, 8, 24
LAYERS = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000, "inf": 10 ** 9}
KINDS = ("greedy", "nodup", "swap1", "swap2", "cross", "near", "smallk", "rand")
OUT = "/home/ubuntu/ckpt/s9v2"
_CAP = {}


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


def gt_pack(gt):
    boxes = np.asarray(gt).reshape(-1, 8, 3)
    polys, bnds = [], []
    for b in boxes:
        pp = poly(b)
        polys.append(pp)
        bnds.append(pp.bounds)
    return {"polys": polys, "bnds": np.array(bnds, float) if bnds else np.zeros((0, 4)),
            "n": len(polys), "alive": np.ones(len(polys), bool)}


def match(det_boxes, det_score, GP, th=0.5):
    if det_boxes is None or len(det_boxes) == 0:
        return 0, 0, 0.0
    scores = np.asarray(det_score).reshape(-1)
    if GP["n"] == 0:
        return 0, len(scores), 0.0
    order = np.argsort(-scores)
    alive = GP["alive"].copy()
    bnds = GP["bnds"]
    tp = fp = 0
    soft = 0.0
    for i in order:
        b = np.asarray(det_boxes[i]).reshape(-1, 3)
        xs, ys = b[:, 0], b[:, 1]
        cand = np.where(alive)[0]
        if cand.size:
            ok = ((bnds[cand, 0] <= xs.max()) & (bnds[cand, 2] >= xs.min())
                  & (bnds[cand, 1] <= ys.max()) & (bnds[cand, 3] >= ys.min()))
            cand = cand[ok]
        if cand.size == 0:
            fp += 1
            continue
        dp = poly(b)
        bj, bi = -1, 0.0
        for j in cand:
            v = iou(dp, GP["polys"][j])
            if v > bi:
                bi, bj = v, j
        if bi < th:
            fp += 1
        else:
            tp += 1
            soft += float(scores[i]) * bi
            alive[bj] = False
    denom = GP["n"] + float(scores.sum())
    return tp, fp, (0.0 if denom <= 0 else 2 * soft / denom)


def pick(cands, budget, kind, fill="skip"):
    chosen, used, cells = [], 0, set()
    for e, b, r, bh, bw in cands:
        if kind == "smallk" and len(chosen) >= 6:
            break
        if kind == "nodup" and (bh, bw) in cells:
            continue
        if used + b > budget:
            if fill == "skip" or kind == "rand":
                continue
            break
        chosen.append((e, b, r, bh, bw)); used += b; cells.add((bh, bw))
    return chosen, used


def build(cands, budget, rng, srcs, fill="skip"):
    out, seen = [], set()
    for kind in KINDS:
        if kind == "cross":
            half = budget // 2
            a, ua = pick([c for c in cands if srcs[c[2]] == "D"], half, "greedy", fill)
            b, ub = pick([c for c in cands if srcs[c[2]] != "D"], half, "greedy", fill)
            chosen, used = a + b, ua + ub
        elif kind == "near":
            base, _ = pick(cands, budget, "greedy", fill)
            if base:
                e0, b0 = base[0][0], base[0][1]
                alt = [c for c in cands if c not in base and abs(c[1] - b0) <= max(1, b0 // 5) and c[0] < e0]
                chosen = base[1:] + (alt[:1] or [])
                used = sum(c[1] for c in chosen)
            else:
                chosen, used = [], 0
        elif kind == "rand":
            legal = [c for c in cands if c[1] <= budget]
            chosen, used = [], 0
            if legal:
                for j in rng.permutation(len(legal)):
                    c = legal[j]
                    if used + c[1] > budget:
                        continue
                    chosen.append(c); used += c[1]
        else:
            chosen, used = pick(cands, budget, kind, fill)
        if kind in ("swap1", "swap2") and chosen:
            for _ in range(1 if kind == "swap1" else 2):
                if not chosen:
                    break
                rest = [c for c in cands if c not in chosen]
                if not rest:
                    break
                drop = min(chosen, key=lambda x: x[0])
                chosen.remove(drop); used -= drop[1]
                for c in rest:
                    if used + c[1] <= budget:
                        chosen.append(c); used += c[1]
                        break
        # === 统一兜底：任何一类候选超预算，从末尾丢块直到合规 ===
        while used > budget and chosen:
            drop = chosen.pop()
            used -= drop[1]
        if used > budget:
            chosen, used = [], 0
        sig = tuple(sorted((c[2], c[3], c[4]) for c in chosen))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((kind, chosen, used))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sentinel", "run"), required=True)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--fill", choices=("skip", "stop"), default="skip")
    ap.add_argument("--layers", default="20k,40k,60k,120k,inf")
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()
    _rg = AV.regroup
    def rg(*a, **k):
        f, m = _rg(*a, **k); _CAP["mask"] = m; return f, m
    AV.regroup = rg
    os.makedirs(OUT, exist_ok=True)

    frames = list(range(args.start, args.start + 1)) if args.phase == "sentinel" and args.frames == 1 \
        else list(range(args.start, args.start + args.frames))
    rng = np.random.default_rng(20261211)
    rows, viol, empty = [], 0, 0
    t0 = time.time()
    nfwd = 0

    with torch.inference_mode():
        for fi, idx in enumerate(frames):
            raw = ds[idx]
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            rl = int(ego["record_len"][0])
            tr = type_rows(raw["ego"])

            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            x = BM.last_feat().detach().clone()
            mask0 = _CAP["mask"].clone()
            scm0 = ego["spatial_correction_matrix"].clone()
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()

            L, H, W = x.shape[1], x.shape[2], x.shape[3]
            nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK
            # === 字节全实算（唯一改动点）===
            bmap, emap = {}, {}
            for r in range(1, rl):
                xf = x[0, r, :, :, :-3]
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        t_ = xf[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK), :]
                        if t_.numel() == 0:
                            continue
                        emap[(r, bh, bw)] = float(t_.abs().mean())
                        bmap[(r, bh, bw)] = int(BM.block_bytes(t_, tau=TAU, bits=BITS))
            cands = sorted([(emap[k], bmap[k], k[0], k[1], k[2]) for k in emap], key=lambda z: -z[0])
            srcs = {r: ("V" if r in tr["V"] else "R" if r in tr["R"] else "D") for r in range(1, rl)}

            jobs = []
            want = [x.strip() for x in args.layers.split(",") if x.strip()]
            for lname, budget in [(k, v) for k, v in LAYERS.items() if k in want]:
                for kind, chosen, used in build(cands, budget, rng, srcs, args.fill):
                    full = np.zeros((L, H, W), np.float32)
                    full[0, :, :] = 1.0
                    for e, b, r, bh, bw in chosen:
                        full[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                    jobs.append((lname, kind, chosen, used, budget, full))

            for s in range(0, len(jobs), args.chunk):
                ch = jobs[s:s + args.chunk]
                B = len(ch)
                X = x.repeat(B, 1, 1, 1, 1)
                keep = torch.from_numpy(np.stack([j[5] for j in ch])).to(dev)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                BM.set_quant(tau=TAU, bits=BITS)
                BM.set_blocks(keep)
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        fused = model.fusion_net(X, mask0.repeat(B, 1), scm0.repeat(B, 1, 1, 1))
                except Exception as _e:
                    if "out of memory" not in str(_e).lower():
                        raise
                    torch.cuda.empty_cache()
                    parts = []
                    for j in range(B):
                        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                        BM.set_quant(tau=TAU, bits=BITS)
                        BM.set_blocks(keep[j:j + 1])
                        with torch.autocast("cuda", dtype=torch.float16):
                            parts.append(model.fusion_net(X[j:j + 1], mask0, scm0))
                        BM.clear_blocks(); BM.clear_quant()
                        torch.cuda.empty_cache()
                    fused = torch.cat(parts, dim=0)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                fused = fused.permute(0, 3, 1, 2).contiguous().float()
                psm = model.cls_head(fused)
                rm = model.reg_head(fused)
                obj = model.obj_head(fused) if getattr(model, "obj_head", None) is not None else None
                nfwd += B
                _gp = {}
                for bi, (lname, kind, chosen, used, budget, _) in enumerate(ch):
                    out = {"psm": psm[bi:bi + 1], "rm": rm[bi:bi + 1]}
                    if obj is not None:
                        out["obj"] = obj[bi:bi + 1]
                    res = ds.post_process(batch, {"ego": out})
                    gtf = res[4] if len(res) >= 5 else res[3]
                    gt = np.asarray(gtf.cpu() if hasattr(gtf, "cpu") else gtf)
                    key = int(gt.shape[0])
                    if key not in _gp:
                        _gp[key] = gt_pack(gt)
                    tp, fp, f1 = match(res[0].cpu().numpy() if res[0] is not None else None,
                                       res[1].cpu().numpy() if res[1] is not None else None, _gp[key])
                    real_bytes = sum(b for _, b, _, _, _ in chosen)
                    ok = (real_bytes <= budget) and (real_bytes == used)
                    if not ok:
                        viol += 1
                        print(f"!! VIOLATION frame {idx} {lname} {kind} used={used} real={real_bytes} cap={budget}", flush=True)
                    if not chosen:
                        empty += 1
                    rows.append({"frame": int(idx), "layer": lname, "kind": kind, "k": len(chosen),
                                 "bytes": int(real_bytes), "gt": int(len(gt)), "valid": bool(ok),
                                 "slots": [[srcs[r], int(r), int(bh), int(bw), round(e, 6), int(b)]
                                           for e, b, r, bh, bw in chosen],
                                 "tp50": tp, "fp50": fp, "soft_f1": round(f1, 5)})
            print(f"[{fi+1}/{len(frames)}] frame {idx} fwd={nfwd} {time.time()-t0:.0f}s viol={viol}", flush=True)
            torch.cuda.empty_cache()
            if (fi + 1) % 20 == 0:
                json.dump({"meta": {"phase": args.phase, "tag": args.tag, "done": fi + 1, "viol": viol},
                           "rows": rows}, open(os.path.join(OUT, f"{args.tag}_partial.json"), "w", encoding="utf-8"),
                          ensure_ascii=False)
                torch.cuda.empty_cache()

    path = os.path.join(OUT, f"{args.tag}.json")
    meta = {"phase": args.phase, "tag": args.tag, "tau": TAU, "bits": BITS, "blk": BLK, "fill": args.fill,
            "frames": frames, "rows": len(rows), "forwards": nfwd,
            "violations": viol, "empty_sets": empty, "secs": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "rows": rows}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", path, json.dumps(meta, ensure_ascii=False))
    if viol:
        print("!! 存在超预算候选，本轮作废")
        sys.exit(2)


if __name__ == "__main__":
    main()

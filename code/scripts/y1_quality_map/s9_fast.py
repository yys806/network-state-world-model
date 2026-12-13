# -*- coding: utf-8 -*-
"""S9 快速版：每帧只跑一次骨干，候选只重跑 fusion_net + heads（批处理）。

原理：模型 forward = extract_features → backbone → regroup(+prior) → fusion_net → heads。
候选之间只有块掩码不同，所以 x（encoder 输入）、mask、scm 每帧算一次即可复用；
候选按 chunk 批处理，只跑 fusion_net + 三个 head。

用法：
  python s9_fast.py --phase bench        # 2 帧 × 全部候选，与 main_m3 对齐验证 + 计时
  python s9_fast.py --phase run --frames 200 --tag f200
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
LAYERS = {"20k": 20000, "60k": 60000, "120k": 120000, "inf": 10 ** 9}
KINDS = ("greedy", "nodup", "swap1", "swap2", "cross", "near", "smallk", "rand")
THS = (0.5,)   # 优化轮：标签与 tp/fp 只算 0.5（0.3/0.7 本轮不用）
OUT = "/home/ubuntu/ckpt/s9"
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
    """每帧一次：GT 多边形 + 包围盒，供候选复用。"""
    boxes = np.asarray(gt).reshape(-1, 8, 3)
    polys, bnds = [], []
    for b in boxes:
        pp = poly(b)
        polys.append(pp); bnds.append(pp.bounds)
    return {"polys": polys, "bnds": np.array(bnds, float) if bnds else np.zeros((0, 4)),
            "n": len(polys), "alive": np.ones(len(polys), bool)}


def match(det_boxes, det_score, GP, th):
    """用包围盒预筛 + 复用 GT 多边形，避免 O(D×G) 次 shapely 求交。"""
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
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        cand = np.where(alive)[0]
        if cand.size:
            ok = (bnds[cand, 0] <= bx1) & (bnds[cand, 2] >= bx0) & (bnds[cand, 1] <= by1) & (bnds[cand, 3] >= by0)
            cand = cand[ok]
        if cand.size == 0:
            fp += 1
            continue
        dp = poly(b)
        best_j, best_iou = -1, 0.0
        for j in cand:
            v = iou(dp, GP["polys"][j])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou < th:
            fp += 1
        else:
            tp += 1
            soft += float(scores[i]) * best_iou
            alive[best_j] = False
    denom = GP["n"] + float(scores.sum())
    return tp, fp, (0.0 if denom <= 0 else 2 * soft / denom)


def pick(cands, budget, kind, rng):
    chosen, used, cells = [], 0, set()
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


def build_candidates(cands, budget, rng, srcs):
    """返回该层去重后的候选列表（每个是 [(e,b,r,bh,bw)]）。"""
    out, seen = [], set()
    for kind in KINDS:
        if kind == "cross":
            half = budget // 2
            a, ua = pick([c for c in cands if srcs[c[2]] == "D"], half, "greedy", rng)
            b, ub = pick([c for c in cands if srcs[c[2]] != "D"], half, "greedy", rng)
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
            chosen, used = [], 0
            if legal:
                for j in rng.permutation(len(legal)):
                    c = legal[j]
                    if used + c[1] > budget:
                        continue
                    chosen.append(c); used += c[1]
        else:
            chosen, used = pick(cands, budget, kind, rng)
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
        sig = tuple(sorted((c[2], c[3], c[4]) for c in chosen))
        for _t in range(3):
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
            sig = tuple(sorted((c[2], c[3], c[4]) for c in chosen))
        if sig in seen:
            legal = [c for c in cands if c[1] <= budget]
            for _r in range(20):
                if not legal:
                    break
                cand2, u2 = [], 0
                for j in rng.permutation(len(legal)):
                    c = legal[j]
                    if u2 + c[1] > budget:
                        continue
                    cand2.append(c); u2 += c[1]
                sig2 = tuple(sorted((c[2], c[3], c[4]) for c in cand2))
                if sig2 not in seen and sig2 != sig:
                    chosen, used, sig = cand2, u2, sig2
                    break
        if sig in seen:
            continue
        seen.add(sig)
        out.append((kind, chosen, used))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("bench", "run"), required=True)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--tag", default="fast")
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()

    # 捕获 regroup 的 mask
    _regroup = AV.regroup
    def regroup_cap(*a, **k):
        f, m = _regroup(*a, **k)
        _CAP["mask"] = m
        return f, m
    AV.regroup = regroup_cap

    os.makedirs(OUT, exist_ok=True)
    if args.phase == "bench":
        frames = [40, 44]
    else:
        frames = list(range(args.start, args.start + args.frames))
    rng = np.random.default_rng(20261210)
    rows = []
    _gp_cache = {}
    t0 = time.time()
    nfwd = 0
    TT = {"full": 0.0, "cand": 0.0, "fuse": 0.0, "post": 0.0}

    with torch.inference_mode():
        for fi, idx in enumerate(frames):
            raw = ds[idx]
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            rl = int(ego["record_len"][0])
            tr = type_rows(raw["ego"])

            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            _t = time.time()
            model(ego)                      # 一次完整前向
            TT["full"] += time.time() - _t
            x = BM.last_feat().detach().clone()
            mask0 = _CAP["mask"].clone()
            scm0 = ego["spatial_correction_matrix"].clone()
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()

            _t = time.time()
            L, H, W = x.shape[1], x.shape[2], x.shape[3]
            nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK
            _bmap = {}
            def b_of(r, bh, bw):
                key = (r, bh, bw)
                if key in _bmap:
                    return _bmap[key]
                xf = x[0, r, :, :, :-3]
                t_ = xf[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK), :]
                v = int(BM.block_bytes(t_, tau=TAU, bits=BITS)) if t_.numel() else 1
                _bmap[key] = v
                return v
            # 向量化块能量：一次 reshape 出 (L, nb_h, nb_w)
            Hp = nb_h * BLK; Wp = nb_w * BLK
            xf_all = x[0, :, :, :, :-3]
            pad = torch.zeros(xf_all.shape[0], Hp, Wp, xf_all.shape[-1], device=xf_all.device, dtype=xf_all.dtype)
            pad[:, :H, :W, :] = xf_all
            eblk = pad.view(pad.shape[0], nb_h, BLK, nb_w, BLK, pad.shape[-1]).abs().mean(dim=(2, 4, 5))
            cands = []
            for r in range(1, rl):
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        cands.append((float(eblk[r, bh, bw]), r, bh, bw))
            cands.sort(key=lambda z: -z[0])
            # 只为前 200 块算字节（三层预算最多用到约 60 块），其余记 1
            cands = [(e, (b_of(r, bh, bw) if i < 200 else 1), r, bh, bw)
                     for i, (e, r, bh, bw) in enumerate(cands)]
            srcs = {r: ("V" if r in tr["V"] else "R" if r in tr["R"] else "D") for r in range(1, rl)}

            TT["cand"] += time.time() - _t
            jobs = []          # (layer, kind, chosen, used, km)
            for lname, budget in LAYERS.items():
                for kind, chosen, used in build_candidates(cands, budget, rng, srcs):
                    km = np.zeros((H, W), np.float32)
                    km[:, :] = 0.0
                    for e, b, r, bh, bw in chosen:
                        km[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                    full = np.zeros((L, H, W), np.float32)
                    full[0, :, :] = 1.0
                    for e, b, r, bh, bw in chosen:
                        full[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                    jobs.append((lname, kind, chosen, used, full))

            for s in range(0, len(jobs), args.chunk):
                ch = jobs[s:s + args.chunk]
                B = len(ch)
                X = x.repeat(B, 1, 1, 1, 1)
                keep = torch.from_numpy(np.stack([j[4] for j in ch])).to(dev)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                BM.set_quant(tau=TAU, bits=BITS)
                BM.set_blocks(keep)
                _t = time.time()
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        fused = model.fusion_net(X, mask0.repeat(B, 1), scm0.repeat(B, 1, 1, 1))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    parts = []
                    for j in range(B):
                        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                        BM.set_quant(tau=TAU, bits=BITS)
                        BM.set_blocks(keep[j:j+1])
                        with torch.autocast("cuda", dtype=torch.float16):
                            parts.append(model.fusion_net(X[j:j+1], mask0, scm0))
                        BM.clear_blocks(); BM.clear_quant()
                        torch.cuda.empty_cache()
                    fused = torch.cat(parts, dim=0)
                TT["fuse"] += time.time() - _t
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                fused = fused.permute(0, 3, 1, 2).contiguous().float()
                with torch.autocast("cuda", enabled=False):
                    psm = model.cls_head(fused)
                    rm = model.reg_head(fused)
                    obj = model.obj_head(fused) if getattr(model, "obj_head", None) is not None else None
                nfwd += B
                for bi, (lname, kind, chosen, used, _) in enumerate(ch):
                    out = {"psm": psm[bi:bi + 1], "rm": rm[bi:bi + 1]}
                    if obj is not None:
                        out["obj"] = obj[bi:bi + 1]
                    _t = time.time()
                    res = ds.post_process(batch, {"ego": out})
                    TT["post"] += time.time() - _t
                    gtf = res[4] if len(res) >= 5 else res[3]
                    gt = np.asarray(gtf.cpu() if hasattr(gtf, "cpu") else gtf)
                    if _gp_cache.get("k") != id(gtf):
                        _gp_cache["k"] = id(gtf); _gp_cache["v"] = gt_pack(gt)
                    GP = _gp_cache["v"]
                    real_used = sum(b_of(r, bh, bw) if (b is None or b == 1) else b for _, b, r, bh, bw in chosen)
                    row = {"frame": int(idx), "layer": lname, "kind": kind, "k": len(chosen),
                           "bytes": int(real_used), "gt": int(len(gt)),
                           "slots": [[srcs[r], int(r), int(bh), int(bw), round(e, 6), int(b)]
                                     for e, b, r, bh, bw in chosen]}
                    _t = time.time()
                    for th in THS:
                        tp, fp, f1 = match(res[0].cpu().numpy() if res[0] is not None else None,
                                           res[1].cpu().numpy() if res[1] is not None else None, GP, th)
                        row[f"tp{int(th*100)}"] = tp; row[f"fp{int(th*100)}"] = fp
                        if th == 0.5:
                            row["soft_f1"] = round(f1, 5)
                    TT["match"] = TT.get("match", 0.0) + (time.time() - _t)
                    rows.append(row)
            print(f"[{fi+1}/{len(frames)}] frame {idx} fwd={nfwd} {time.time()-t0:.0f}s", flush=True)
            if (fi + 1) % 20 == 0:
                ck = os.path.join(OUT, f"{args.phase}_{args.tag}_partial.json")
                json.dump({"meta": {"phase": args.phase, "done_frames": fi + 1, "chunk": args.chunk,
                                    "forwards": nfwd, "tau": TAU}, "rows": rows},
                          open(ck, "w", encoding="utf-8"), ensure_ascii=False)
                torch.cuda.empty_cache()

    path = os.path.join(OUT, f"{args.phase}_{args.tag}.json")
    meta = {"phase": args.phase, "tau": TAU, "chunk": args.chunk, "forwards": nfwd,
            "frames": frames, "rows": len(rows), "secs": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "rows": rows}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", path, json.dumps(meta, ensure_ascii=False))
    print("耗时拆分", {k: round(v, 1) for k, v in TT.items()})


if __name__ == "__main__":
    main()

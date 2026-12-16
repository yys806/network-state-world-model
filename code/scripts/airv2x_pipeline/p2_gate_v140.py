#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 1.4.0 判雷实验：选块策略差异与集合上界（30 分钟版）

口径（与 1.3.x 一致）：
  - 数据：/home/ubuntu/val（AirV2X 1223 帧），取 6 帧分散时段
  - 检测器：V2XViT 官方 best.pth，冻结
  - 块：24 格一块；ego 不传不量化
  - 预算：10 kB / 20 kB（纯载荷，不含元数据；元数据另记 6504 B 作参考）

每帧每预算跑：
  - 能量贪心（装不下即停，τ=0）
  - 8 个随机可行子集（同预算，τ=0）
  → 用逐帧代理分 TP − 1.2·FP 挑最优子集，拼起来算「代理 oracle」

锚点：全传（τ=0，所有块）、纯自车（非 ego 全屏蔽）
输出：/home/ubuntu/ckpt/p2_gate_20261206.json
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
from opencood.utils import eval_utils                             # noqa: E402
import v2xvit_blockmask_v4 as BM                                  # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.idxs[i], self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def slice_ranked(feat, cells, nb_h, nb_w):
    L, H, W, C = feat.shape
    out = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                h0, h1 = bh * cells, min(H, (bh + 1) * cells)
                w0, w1 = bw * cells, min(W, (bw + 1) * cells)
                blk = feat[l, h0:h1, w0:w1, :]
                if blk.numel():
                    out.append((float(blk.abs().mean()), l, bh, bw, blk))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="120,320,520,720,920,1120")
    ap.add_argument("--budgets", default="10240,20480")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--nrand", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/ubuntu/ckpt/p2_gate_20261206.json")
    args = ap.parse_args()

    idxs = [int(x) for x in args.frames.split(",")]
    budgets = [int(x) for x in args.budgets.split(",")]

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    assert len(ds) == 1223, f"数据集应 1223 帧，实际 {len(ds)}"
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    pols = ["ALL_RAW", "EGO_ONLY", "EN_GREEDY", "RANDOM_MEAN", "ORACLE_PROXY"]
    for B in budgets:
        pols += [f"GREEDY_B{B//1024}K", f"RANDOM_MEAN_B{B//1024}K", f"ORACLE_B{B//1024}K"]
    pols += [f"RANDOM_{i:02d}_B{B//1024}K" for B in budgets for i in range(args.nrand)]
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in set(pols)}
    info = {p: [] for p in set(pols)}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map, keep):
        BM.clear_blocks()
        BM.clear_quant()
        Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
        if tau_map is not None:
            BM.set_quant_map(tau_map, bits=8, cells=args.cells)
        if keep is not None:
            kg = torch.from_numpy(keep).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
            BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    def record(p, res, gtf, extra=None):
        if p not in stats:
            stats[p] = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
        if p not in info:
            info[p] = []
        n_pred = int(res[1].shape[0]) if res[1] is not None else 0
        seg = {}
        for th in (0.3, 0.5, 0.7):
            n0 = len(stats[p][th]["tp"])
            f0 = len(stats[p][th]["fp"])
            eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
            assert len(stats[p][th]["tp"]) - n0 == n_pred
            assert len(stats[p][th]["fp"]) - f0 == n_pred
            seg[th] = (n0, len(stats[p][th]["tp"]))
        rec = {"seg": seg, "gt": int(gtf.shape[0]), "pred": n_pred}
        if extra:
            rec.update(extra)
        info[p].append(rec)
        return rec


    t0 = time.time()
    rng = random.Random(args.seed)
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks()
            BM.clear_quant()
            model(batch["ego"])          # 取特征
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells
            ranked = slice_ranked(x, args.cells, nb_h, nb_w)
            cache = {}
            for r in ranked:
                cache[(r[1], r[2], r[3])] = {t: float(BM.block_bytes(r[4], tau=t))
                                             for t in (0.0, 0.05, 0.1, 0.2)}

            # ---- 锚点：全传 / 纯自车 ----
            res_full = run(batch, None, None)
            gtf_f = res_full[4] if len(res_full) >= 5 else res_full[3]
            record("ALL_RAW", res_full, gtf_f, {"blocks": len(ranked)})

            km_ego = np.zeros((L, nb_h, nb_w), dtype=bool)
            km_ego[0, :, :] = True
            tm_ego = np.zeros((L, nb_h, nb_w), dtype=np.float32)
            res_ego = run(batch, tm_ego, km_ego)
            gtf_e = res_ego[4] if len(res_ego) >= 5 else res_ego[3]
            record("EGO_ONLY", res_ego, gtf_e, {"blocks": 1})

            for B in budgets:
                tag = f"B{B//1024}K"
                def fill_s3():
                    used_, sel_ = 0, []
                    for i, r in enumerate(ranked):
                        tau_ = 0.05 if i < 20 else 0.20
                        b_ = cache[(r[1], r[2], r[3])][tau_]
                        if used_ + b_ > B:
                            break
                        used_ += b_
                        sel_.append((r, tau_, b_))
                    return sel_, used_

                sel3, used3 = fill_s3()
                tm3 = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km3 = np.zeros((L, nb_h, nb_w), dtype=bool)
                km3[0, :, :] = True
                for r, tau_, b_ in sel3:
                    tm3[r[1], r[2], r[3]] = tau_
                    km3[r[1], r[2], r[3]] = True
                res3 = run(batch, tm3, km3)
                g3 = res3[4] if len(res3) >= 5 else res3[3]
                record(f"HEADTAIL_{tag}", res3, g3, {"blocks": len(sel3), "used": int(used3)})

                # S9 口径（1.3.7）：能量前 9 块，τ=0，不管预算（20,969 B 量级）
                sel9 = ranked[:9]
                tm9 = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km9 = np.zeros((L, nb_h, nb_w), dtype=bool)
                km9[0, :, :] = True
                u9 = 0
                for r in sel9:
                    tm9[r[1], r[2], r[3]] = 0.2
                    km9[r[1], r[2], r[3]] = True
                    u9 += cache[(r[1], r[2], r[3])][0.2]
                res9 = run(batch, tm9, km9)
                g9 = res9[4] if len(res9) >= 5 else res9[3]
                record(f"TOP9_{tag}", res9, g9, {"blocks": len(sel9), "used": int(u9)})

                # S9stop：前 9 块里装不下就停（τ=0，按预算断）
                sel9s, u9s = [], 0
                for r in sel9:
                    b9 = cache[(r[1], r[2], r[3])][0.2]
                    if u9s + b9 > B:
                        break
                    u9s += b9
                    sel9s.append(r)
                tm9s = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km9s = np.zeros((L, nb_h, nb_w), dtype=bool)
                km9s[0, :, :] = True
                for r in sel9s:
                    tm9s[r[1], r[2], r[3]] = 0.2
                    km9s[r[1], r[2], r[3]] = True
                res9s = run(batch, tm9s, km9s)
                g9s = res9s[4] if len(res9s) >= 5 else res9s[3]
                record(f"TOP9STOP_{tag}", res9s, g9s, {"blocks": len(sel9s), "used": int(u9s)})

                # S43 口径（1.3.7）：能量序，单块上限 3,125 B，装不下跳过，直到预算满
                CAP = 3125

                def fit_tau(r):
                    b_ = cache[(r[1], r[2], r[3])][0.2]
                    return (0.2, b_) if b_ <= CAP else (None, None)

                sel43, used43 = [], 0
                for r in ranked:
                    t_, b_ = fit_tau(r)
                    if t_ is None:
                        continue
                    if used43 + b_ > B:
                        continue
                    used43 += b_
                    sel43.append((r, t_, b_))
                tm43 = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km43 = np.zeros((L, nb_h, nb_w), dtype=bool)
                km43[0, :, :] = True
                for r, t_, b_ in sel43:
                    tm43[r[1], r[2], r[3]] = t_
                    km43[r[1], r[2], r[3]] = True
                res43 = run(batch, tm43, km43)
                g43 = res43[4] if len(res43) >= 5 else res43[3]
                record(f"FILL_{tag}", res43, g43, {"blocks": len(sel43), "used": int(used43)})

                # 能量贪心
                sel, used = [], 0
                for r in ranked:
                    b = cache[(r[1], r[2], r[3])][0.0]
                    if used + b > B:
                        continue
                    used += b
                    sel.append(r)
                assert sel, "贪心子集为空"

                def run_sel(sel_):
                    tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                    km = np.zeros((L, nb_h, nb_w), dtype=bool)
                    km[0, :, :] = True
                    for r in sel_:
                        tm[r[1], r[2], r[3]] = 0.0
                        km[r[1], r[2], r[3]] = True
                    return run(batch, tm, km)

                res = run_sel(sel)
                gtf = res[4] if len(res) >= 5 else res[3]
                record(f"GREEDY_{tag}", res, gtf, {"blocks": len(sel), "used": int(used)})

                # 随机可行子集
                pool = list(ranked)
                frame_rand = []
                for i in range(args.nrand):
                    rng.shuffle(pool)
                    s2, u2 = [], 0
                    for r in pool:
                        t_, b_ = fit_tau(r)
                        if t_ is None:
                            continue
                        if u2 + b_ > B:
                            continue
                        u2 += b_
                        s2.append((r, t_, b_))
                    tm2 = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                    km2 = np.zeros((L, nb_h, nb_w), dtype=bool)
                    km2[0, :, :] = True
                    for r, t_, b_ in s2:
                        tm2[r[1], r[2], r[3]] = t_
                        km2[r[1], r[2], r[3]] = True
                    r2 = run(batch, tm2, km2)
                    g2 = r2[4] if len(r2) >= 5 else r2[3]
                    rec = record(f"RANDOM_{i:02d}_{tag}", r2, g2,
                                 {"blocks": len(s2), "used": int(u2), "frame": int(idx)})
                    # 代理分：TP@0.5 − 1.2×FP@0.5（本帧增量）
                    a0, a1 = rec["seg"][0.5]
                    tp = sum(stats[f"RANDOM_{i:02d}_{tag}"][0.5]["tp"][a0:a1])
                    fp = sum(stats[f"RANDOM_{i:02d}_{tag}"][0.5]["fp"][a0:a1])
                    frame_rand.append((tp - 1.2 * fp, s2, u2))
                # 能量贪心的代理分
                a0, a1 = info[f"FILL_{tag}"][-1]["seg"][0.5]
                tp_e = sum(stats[f"FILL_{tag}"][0.5]["tp"][a0:a1])
                fp_e = sum(stats[f"FILL_{tag}"][0.5]["fp"][a0:a1])
                best = max(frame_rand, key=lambda t: t[0]) if frame_rand else (0, [], 0)
                picked_s43 = (tp_e - 1.2 * fp_e) >= best[0]
                chosen = list(sel43) if picked_s43 else list(best[1])
                tmO = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                kmO = np.zeros((L, nb_h, nb_w), dtype=bool)
                kmO[0, :, :] = True
                for r, t_, b_ in chosen:
                    tmO[r[1], r[2], r[3]] = t_
                    kmO[r[1], r[2], r[3]] = True
                rec_b = record(f"ORACLE_{tag}", run(batch, tmO, kmO), gtf,
                               {"blocks": len(chosen), "frame": int(idx),
                                "picked": "S43" if picked_s43 else "random"})
                print(f"  frame {idx} {tag}: greedy {len(sel)}块/{used}B "
                      f"S43 proxy={tp_e - 1.2 * fp_e:.1f}; rand best proxy={best[0]:.1f}; "
                      f"oracle -> {rec_b['picked']}", flush=True)

            print(f"[{step+1}/{len(idxs)}] frame {idx} done {time.time()-t0:.0f}s", flush=True)

    el = time.time() - t0
    report = {}
    for p in sorted(info):
        it = info[p]
        if not it:
            continue
        st = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
        for rec in it:
            for th in (0.3, 0.5, 0.7):
                a0, a1 = rec["seg"][th]
                st[th]["tp"] += list(stats[p][th]["tp"][a0:a1])
                st[th]["fp"] += list(stats[p][th]["fp"][a0:a1])
                st[th]["score"] += list(stats[p][th]["score"][a0:a1])
        gt_sub = int(sum(r["gt"] for r in it))
        for th in (0.3, 0.5, 0.7):
            st[th]["gt"] = gt_sub
        sp = f"/home/ubuntu/ckpt/p2gate/{p}"
        os.makedirs(sp, exist_ok=True)
        r = eval_utils.eval_final_results(st, sp)
        a = tuple(round(float(v) * (1.0 if max(r) > 1.0 else 100.0), 4) for v in r)
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                     "frames": len(it), "gt": gt_sub,
                     "blocks_mean": round(float(np.mean([x.get("blocks", 0) for x in it])), 1),
                     "used_mean": int(np.mean([x.get("used", 0) for x in it]))}
        print(f"  {p:18s} AP30/50/70={a} 块={report[p]['blocks_mean']}", flush=True)

    # 汇总：随机子集的均值与离散度
    for B in budgets:
        tag = f"B{B//1024}K"
        vals = [report[f"RANDOM_{i:02d}_{tag}"]["AP50"] for i in range(args.nrand)
                if f"RANDOM_{i:02d}_{tag}" in report]
        if vals:
            report[f"RANDOM_SUMMARY_{tag}"] = {
                "AP50_mean": round(float(np.mean(vals)), 4),
                "AP50_min": round(float(min(vals)), 4),
                "AP50_max": round(float(max(vals)), 4),
                "n": len(vals)}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"idxs": idxs, "budgets": budgets, "nrand": args.nrand,
                   "elapsed_s": round(el, 1), "results": report}, fh,
                  ensure_ascii=False, indent=1)
    print(f"\n完成 {len(idxs)} 帧 {el:.0f}s → {args.out}")


if __name__ == "__main__":
    main()

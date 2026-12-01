#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.3：全传同口径基准 + P3 干净对照 + 两段式（头部放开）

GPT 与 Gemini 一致：先在未参与调参的帧上验证冻结 S3，再做别的。
策略（每帧预算 180 KB）：
  U1   均匀 τ=0.1（基线）
  S3   前 20 块 τ=0.05，其余 τ=0.20，装不下就停（冻结档位，与 perblock_tau.py 完全一致）
  P3   机制对照：**强制先装满 20 个随机 τ=0.05 块**，其余 τ=0.20 按能量序填
  T1   两段式，第二段按效用÷字节比（GPT 派）
  T2   两段式，第二段按能量序（Gemini 派）
两段式参数固定，不在测试集上调：k_head=20, τ_head=0.05, τ_tail=0.20；头部不设预算份额上限（2026-11-29 Gemini 审出 0.5·B 会让 180 KB 只装 12 块）。\n  F_fp32 原始前向（零成本）、F_int8 全块 τ=0 + INT8（与压缩策略同口径）。
帧集：默认 = 全集 1223 帧（与此前所有结果同口径）；--dev 只跑 136 调参帧。
汇总：每个策略分两组报 AP —— all（全部跑的帧）与 holdout（去掉 136 调参帧）。
注意：本脚本是「本地注入 τ 与掩码」的性能上界评测，不是真实编解码闭环（GPT 2026-11-29 审出，下一轮补）。
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code")   # 优云
sys.path.insert(0, "/root/code")            # AutoDL 兼容
sys.path.insert(0, "/home/ubuntu")          # v2xvit_blockmask_v4.py 所在目录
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
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--dev", action="store_true", help="切回 136 调参帧")
    ap.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 帧（自检用）")
    ap.add_argument("--seed", type=int, default=0, help="P3 随机块选择的种子（默认 0，与历史结果一致）")
    ap.add_argument("--only", default="", help="逗号分隔，只跑这些策略（如 P3 或 P3,F_int8），空=全部")
    ap.add_argument("--dev-mode", default="head", choices=["head", "uniform"],
                    help="136 调参帧的选法：head=前 136 帧（历史口径，存时序泄漏风险）；uniform=每 9 帧取 1 帧（防泄漏）")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="184320,368640")
    ap.add_argument("--out", default="/home/ubuntu/ckpt/perblock.json")
    ap.add_argument("--pickle", default="/home/ubuntu/ckpt/perblock_tpfp.pkl")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    # 策略：(名字, 填装函数)，填装函数接收 ranked, cache, B，返回 [(l,bh,bw,tau,b)]
    K_HEAD, TAU_HEAD, TAU_TAIL, HEAD_SHARE = 20, 0.05, 0.20, 0.5

    def _b(cache, r, t):
        return cache[(r[1], r[2], r[3])]["b"][t]

    def fill_u1(ranked, cache, B):
        used, sel = 0, []
        for r in ranked:
            b = _b(cache, r, 0.1)
            if used + b > B:
                break
            used += b; sel.append((r, 0.1, b))
        return sel

    def fill_s3(ranked, cache, B):
        used, sel = 0, []
        for i, r in enumerate(ranked):
            tau = TAU_HEAD if i < K_HEAD else TAU_TAIL
            b = _b(cache, r, tau)
            if used + b > B:
                break
            used += b; sel.append((r, tau, b))
        return sel

    def fill_p3(ranked, cache, B, low):
        # 修正（2026-11-29 两家审出）：必须先强制装满 K_HEAD 个随机 τ=0.05 块，
        # 否则随机块大多排在能量序后面被 break 掉，实际只有 ~3 块低 τ，对照不干净。
        used, sel, taken = 0, [], set()
        for i in sorted(low):
            r = ranked[i]
            b = _b(cache, r, TAU_HEAD)
            if used + b > B:
                continue
            used += b; sel.append((r, TAU_HEAD, b)); taken.add((r[1], r[2], r[3]))
        for r in ranked:
            if (r[1], r[2], r[3]) in taken:
                continue
            b = _b(cache, r, TAU_TAIL)
            if used + b > B:
                break
            used += b; sel.append((r, TAU_TAIL, b))
        return sel

    def fill_head(ranked, cache, B):
        """S3 的头部选择（装不下即 break）。T1/T2 复用它，保证头部集合与 S3 完全相同，
        只比较尾部策略 —— GPT 2026-11-29 指出用 continue 会让头部块数多于 S3，破坏对照。"""
        used, head, taken = 0, [], set()
        for r in ranked[:K_HEAD]:
            b = _b(cache, r, TAU_HEAD)
            if used + b > B:
                break
            used += b; head.append((r, TAU_HEAD, b)); taken.add((r[1], r[2], r[3]))
        return head, used, taken

    def fill_two(ranked, cache, B, rule):
        # 头部与 S3 完全一致；把头部剩余预算交给尾部（这是两段式的本意）
        sel, used, taken = fill_head(ranked, cache, B)
        rest = [r for r in ranked if (r[1], r[2], r[3]) not in taken]
        if rule == "ratio":
            rest.sort(key=lambda r: -(r[0] / max(_b(cache, r, TAU_TAIL), 1)))
        for r in rest:
            b = _b(cache, r, TAU_TAIL)
            if used + b > B:
                continue
            used += b; sel.append((r, TAU_TAIL, b))
        return sel

    schemes = ["U1", "S3", "P3", "T1", "T2"]
    pols = [f"{name}_B{B//1024}K" for name in schemes for B in budgets] + ["F_fp32", "F_int8"]
    if args.only:
        _keep = {x.strip() for x in args.only.split(",") if x.strip()}
        pols = [p for p in pols if p.split("_B")[0] in _keep or p in _keep]
        print(f"[only] 只跑 {pols}", flush=True)
    assert len(set(pols)) == len(pols), "预算落在同一 KB 桶导致策略名碰撞"
    budget_of = {f"{name}_B{B//1024}K": B for name in schemes for B in budgets}

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    # 2026-12-01：完整 1223 帧在 /home/ubuntu/val（airv2x/val 是残缺的 336 帧副本）
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    all_idx = list(range(0, len(ds), args.stride))
    if args.dev_mode == "uniform":
        # 每 9 帧取 1 帧 ≈ 136 帧，均匀覆盖全程，避免相邻帧高度相关造成的泄漏
        dev_idx = set(all_idx[::9])
    else:
        dev_idx = set(all_idx[:136])
    if len(dev_idx) != 136:
        print(f"[warn] dev_idx 只有 {len(dev_idx)} 帧（需要 1223 帧数据 + stride=8 才够 136）；"
              f"当前数据集 {len(ds)} 帧、stride={args.stride}。数据未齐时 holdout 分组不可信，"
              f"只用于冒烟与趋势验证。", flush=True)
    if args.dev:
        idxs = sorted(dev_idx)
    else:
        idxs = list(range(len(ds)))            # 默认全集 1223，与此前所有结果同口径
    if args.limit:
        idxs = idxs[:args.limit]
    is_dev = np.array([i in dev_idx for i in idxs], dtype=bool)
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧（其中调参帧 {int(is_dev.sum())}）；"
          f"预算 {[b//1024 for b in budgets]} KB；方案 {schemes}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=6, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map, keep_blocks):
        BM.clear_blocks()
        BM.clear_quant()
        Hf, Wf = BM.last_feat().shape[2], BM.last_feat().shape[3]
        BM.set_quant_map(tau_map, bits=8, cells=args.cells)
        kg = torch.from_numpy(keep_blocks).repeat_interleave(args.cells, 1).repeat_interleave(args.cells, 2)
        BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    t0 = time.time()
    rng = random.Random(args.seed)
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            assert int(idx) == int(idxs[step])
            frame_dev = int(idx) in dev_idx
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks()
            BM.clear_quant()
            out_full = model(batch["ego"])     # 原始推理：既取 feat，也直接作全传基准
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0].detach()
            L, H, W, C = x.shape
            nb_h = (H + args.cells - 1) // args.cells
            nb_w = (W + args.cells - 1) // args.cells
            ranked = slice_ranked(x, args.cells, nb_h, nb_w)

            # 按档算字节：cache[r] = {"b": {tau: bytes}}
            cache = {}
            for r in ranked:
                cache[r] = {"b": {t: BM.block_bytes(r[4], tau=t) for t in (0.0, 0.1, TAU_HEAD, TAU_TAIL)}}
            # 说明：cache 以 tuple 对象本身为键；ranked 内各元素是不同对象，id 唯一，
            # 查找走 hash(tuple) 会对 Tensor 求 hash —— 为避免这一点，统一用 (l,bh,bw) 做键
            for r in list(cache.keys()):
                cache[(r[1], r[2], r[3])] = cache.pop(r)
            low = set(rng.sample(range(len(ranked)), min(K_HEAD, len(ranked))))

            def record(p, res, used, n, n_low, gtf):
                n_pred = int(res[1].shape[0]) if res[1] is not None else 0
                seg = {}
                for th in (0.3, 0.5, 0.7):
                    n0 = len(stats[p][th]["tp"])
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    assert len(stats[p][th]["tp"]) - n0 == n_pred
                    seg[th] = (n0, len(stats[p][th]["tp"]))
                info[p].append({"take": n, "used": int(used), "n_low": n_low,
                                "dev": bool(frame_dev), "gt": int(gtf.shape[0]), "seg": seg})

            # ---- F_full：全块 τ=0 不截断，与预算无关，每帧只跑一次 ----
            # 复用上面那次原始推理的输出，不额外增加推理成本（v4 在无注入时等价于原始前向）
            sel_full = [(r, 0.0, _b(cache, r, 0.0)) for r in ranked if r[1] >= 1]
            bytes_full = sum(b for _, _, b in sel_full)

            for B in budgets:
                plans = {"U1": fill_u1(ranked, cache, B),
                         "S3": fill_s3(ranked, cache, B),
                         "P3": fill_p3(ranked, cache, B, low),
                         "T1": fill_two(ranked, cache, B, "ratio"),
                         "T2": fill_two(ranked, cache, B, "energy")}
                if args.only:
                                keep = {x.strip() for x in args.only.split(",") if x.strip()}
                                bad = keep - {"U1", "S3", "P3", "T1", "T2", "F_fp32", "F_int8"}
                                if bad:
                                    raise ValueError(f"--only 里有非法策略名: {bad}；合法值 U1/S3/P3/T1/T2/F_fp32/F_int8")
                                plans = {k: v for k, v in plans.items() if k in keep}
                for name, sel in plans.items():
                    tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                    tm[0, :, :] = 1.0
                    km = np.zeros((L, nb_h, nb_w), dtype=bool)
                    km[0, :, :] = True
                    used, n, n_low = 0, 0, 0
                    for r, tau, b in sel:
                        e, l, bh, bw, blk = r
                        used += b
                        tm[l, bh, bw] = tau
                        km[l, bh, bw] = True
                        n += 1
                        n_low += int(tau == TAU_HEAD)
                    assert n > 0, f"{name}_B{B//1024}K 选中块数为 0（静默失效）"
                    if name == "P3" and n_low < K_HEAD:
                        print(f"  [warn] P3_B{B//1024}K 低 τ 块 {n_low} < {K_HEAD}（预算不足，对照强度下降）",
                              flush=True)
                    assert used == sum(b for _, _, b in sel) and used <= B
                    assert n == int(km[1:].sum())
                    res = run(batch, tm, km)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    record(f"{name}_B{B//1024}K", res, used, n, n_low, gtf)

            # 全传基准放在所有压缩策略之后跑，避免 post_process 若原地改 batch 污染基线（GPT 审出）
            # 2026-11-30：--only 时跳过未选中的全传策略，省算力（Gemini 审出白烧）
            _need = (not args.only) or ("F_fp32" in args.only.split(","))
            if _need:
                res_full = ds.post_process(batch, {"ego": out_full})
                gtf_f = res_full[4] if len(res_full) >= 5 else res_full[3]
                record("F_fp32", res_full, bytes_full, len(sel_full), 0, gtf_f)
            _need8 = (not args.only) or ("F_int8" in args.only.split(","))
            if _need8:
                tm8 = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km8 = np.ones((L, nb_h, nb_w), dtype=bool)
                res8 = run(batch, tm8, km8)
                gtf8 = res8[4] if len(res8) >= 5 else res8[3]
                record("F_int8", res8, bytes_full, len(sel_full), 0, gtf8)

            if (step + 1) % 10 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

    report, sub = {}, {}
    for p in pols:
        it = info[p]
        if not it:
            print(f"  [skip] {p} 本次没有帧结果（可能被 --only 排除）", flush=True)
            continue
        Bpol = budget_of.get(p)
        used_all = [i["used"] for i in it]
        entry = {}
        dev_flags = np.array([i["dev"] for i in it], dtype=bool)
        for tag, mask in (("all", np.ones(len(it), bool)), ("holdout", ~dev_flags)):
            sel_f = np.nonzero(mask)[0]
            n = len(sel_f)
            if n == 0:
                entry[tag] = {"AP30": None, "AP50": None, "AP70": None, "frames": 0,
                              "blocks": None, "n_low": None, "used": None,
                              "used_max": None, "used_p95": None, "n_over": None}
                print(f"  [{tag:7s} n=   0] {p:12s} （空集，跳过）", flush=True)
                continue
            assert stats[p][0.5]["gt"] == sum(x["gt"] for x in it), "累计 GT 与逐帧 GT 之和不一致"
            assert len(stats[p][0.5]["tp"]) == sum(x["seg"][0.5][1] - x["seg"][0.5][0] for x in it)
            st = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
            for f in sel_f:
                for th in (0.3, 0.5, 0.7):
                    s_ = stats[p][th]
                    a0, a1 = it[f]["seg"][th]
                    st[th]["tp"] += list(s_["tp"][a0:a1]); st[th]["fp"] += list(s_["fp"][a0:a1])
                    st[th]["score"] += list(s_["score"][a0:a1])
            gt_sub = int(sum(it[f]["gt"] for f in sel_f))
            for th in (0.3, 0.5, 0.7):
                st[th]["gt"] = gt_sub
            sp = f"/home/ubuntu/ckpt/s3v_sub/seed{args.seed}/{tag}_{p}"
            os.makedirs(sp, exist_ok=True)
            r = eval_utils.eval_final_results(st, sp)
            a = tuple(round(float(x) * (1.0 if max(r) > 1.0 else 100.0), 4) for x in r)
            used_sub = [it[f]["used"] for f in sel_f]
            entry[tag] = {"AP30": a[0], "AP50": a[1], "AP70": a[2], "frames": n, "gt": gt_sub,
                          "blocks": round(float(np.mean([it[f]["take"] for f in sel_f])), 1),
                          "n_low": round(float(np.mean([it[f]["n_low"] for f in sel_f])), 1),
                          "used": int(np.mean(used_sub)),
                          "used_max": int(max(used_sub)), "used_p95": int(np.percentile(used_sub, 95)),
                          "n_over": int(sum(u > Bpol for u in used_sub)) if Bpol else 0}
            print(f"  [{tag:7s} n={n:4d}] {p:12s} AP30/50/70={a} 块/帧={entry[tag]['blocks']:5.1f} "
                  f"低τ块={entry[tag]['n_low']:4.1f} 用{entry[tag]['used']:7d}B max={entry[tag]['used_max']}",
                  flush=True)
        report[p] = dict(entry["all"])
        sub[p] = entry

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"frames": len(idxs), "budgets": budgets, "n_dev": int(is_dev.sum()),
                   "schemes": schemes, "dev": args.dev, "results": report, "split": sub,
                   "seed": args.seed, "only": args.only, "stride": args.stride},
                  fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "is_dev": is_dev.tolist(), "stats": stats, "info": info,
                     "seed": args.seed, "only": args.only}, fh)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
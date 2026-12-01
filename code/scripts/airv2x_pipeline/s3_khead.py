#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.4：头部块数 K 扫描（S3 与 T1 各扫 K）

两家（GPT/Gemini 2026-11-29）一致要求：2.3.3 把 K 固定成 20，是拍的，必须扫一遍确认。
同时 T1 在 180 KB 的头部容量依赖 K，扫 K 才能分清「两段式在小预算只是被头部挤死」。

策略：U1（锚点，必须复现）＋ 每个 K 下的 S3 与 T1（T1 尾部按效用÷字节比）。
帧集：默认 136 调参帧（调参就该在调参集上做）；--full 跑全集 1223。
断点：每 50 帧落 partial，同命令重跑自动续（2026-11-29 实例被关机丢 190 帧的教训）。
本脚本不评全传（F_fp32/F_int8 已在 2.3.3 里跑过，不必重复）。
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

sys.path.insert(0, "/root/code")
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
    ap.add_argument("--full", action="store_true", help="跑全集 1223（默认只跑 136 调参帧）")
    ap.add_argument("--kheads", default="4,8,12,16,20,24,32,48")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--keep-partial", action="store_true", help="跑完保留断点文件（调试用）")
    ap.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 帧（自检用）")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="184320,368640")
    ap.add_argument("--out", default="/root/ckpt/khead.json")
    ap.add_argument("--pickle", default="/root/ckpt/khead_tpfp.pkl")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    kheads = [int(x) for x in args.kheads.split(",")]
    assert all(1 <= k <= 64 for k in kheads), kheads
    # 策略：(名字, 填装函数)，填装函数接收 ranked, cache, B，返回 [(l,bh,bw,tau,b)]
    TAU_HEAD, TAU_TAIL = 0.05, 0.20     # K 由 --kheads 扫，不写死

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

    def fill_s3(ranked, cache, B, k):
        used, sel = 0, []
        for i, r in enumerate(ranked):
            tau = TAU_HEAD if i < k else TAU_TAIL
            b = _b(cache, r, tau)
            if used + b > B:
                break
            used += b; sel.append((r, tau, b))
        return sel

    def fill_head(ranked, cache, B, k):
        """S3 的头部选择（装不下即 break）。T1/T2 复用它，保证头部集合与 S3 完全相同，
        只比较尾部策略 —— GPT 2026-11-29 指出用 continue 会让头部块数多于 S3，破坏对照。"""
        used, head, taken = 0, [], set()
        for r in ranked[:k]:
            b = _b(cache, r, TAU_HEAD)
            if used + b > B:
                break
            used += b; head.append((r, TAU_HEAD, b)); taken.add((r[1], r[2], r[3]))
        return head, used, taken

    def fill_two(ranked, cache, B, rule, k):
        # 头部与 S3 完全一致；把头部剩余预算交给尾部（这是两段式的本意）
        sel, used, taken = fill_head(ranked, cache, B, k)
        rest = [r for r in ranked if (r[1], r[2], r[3]) not in taken]
        if rule == "ratio":
            rest.sort(key=lambda r: -(r[0] / max(_b(cache, r, TAU_TAIL), 1)))
        for r in rest:
            b = _b(cache, r, TAU_TAIL)
            if used + b > B:
                continue
            used += b; sel.append((r, TAU_TAIL, b))
        return sel

    schemes = ["U1"] + [f"K{k}_S3" for k in kheads] + [f"K{k}_T1" for k in kheads]
    pols = [f"{name}_B{B//1024}K" for name in schemes for B in budgets]
    assert len(set(pols)) == len(pols), "预算落在同一 KB 桶导致策略名碰撞"
    budget_of = {f"{name}_B{B//1024}K": B for name in schemes for B in budgets}

    cfg = yu.load_yaml("/root/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/root/airv2x/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/root/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    all_idx = list(range(0, len(ds), args.stride))
    dev_idx = set(all_idx[:136])
    assert len(dev_idx) == 136
    if args.full:
        idxs = list(range(len(ds)))
    else:
        idxs = sorted(dev_idx)                 # 调参就在调参集上做
    if args.limit:
        idxs = idxs[:args.limit]
    is_dev = np.array([i in dev_idx for i in idxs], dtype=bool)
    print(f"数据集 {len(ds)} 帧，本次 {len(idxs)} 帧（其中调参帧 {int(is_dev.sum())}）；"
          f"预算 {[b//1024 for b in budgets]} KB；方案 {schemes}", flush=True)

    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in pols}
    info = {p: [] for p in pols}

    partial = args.out + ".partial.pkl"
    # fingerprint：帧集、策略表、预算、K、块大小、stride、τ 全部纳入，任一变化都不许续跑
    FP = {"idxs": idxs, "pols": pols, "budgets": budgets, "kheads": kheads,
          "cells": args.cells, "stride": args.stride, "full": bool(args.full),
          "tau_head": TAU_HEAD, "tau_tail": TAU_TAIL}
    done = 0
    if args.no_resume and os.path.exists(partial):
        os.remove(partial)          # --no-resume 时清掉旧断点，避免下次误续
        print("已删除旧 partial（--no-resume）", flush=True)
    if os.path.exists(partial) and not args.no_resume:
        try:
            d = pickle.load(open(partial, "rb"))
            if d.get("fp") != FP:
                print("partial 的配置指纹不一致（帧集/策略/预算/K/cells/τ 有变动），从头跑", flush=True)
            else:
                stats, info, done = d["stats"], d["info"], d["done"]
                assert 0 <= done <= len(idxs), f"断点 done={done} 越界"
                bad = [p for p in pols if len(info[p]) != done]
                assert not bad, f"断点信息与 done 不符：{bad[:3]}"
                for p in pols:
                    tot = sum(b - a for th in (0.3, 0.5, 0.7) for a, b in
                              [it["seg"][th] for it in info[p]])
                    assert len(stats[p][0.5]["tp"]) == tot, f"{p} 断点 tp 长度与 seg 总长不符"
                print(f"续跑：已完成 {done}/{len(idxs)} 帧，从这里继续", flush=True)
        except Exception as e:
            print(f"partial 校验失败（{e}），从头跑", flush=True)
            done = 0
            stats = {q: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
                     for q in pols}
            info = {q: [] for q in pols}
    run_idxs = idxs[done:]

    loader = DataLoader(IdxDS(ds, run_idxs), batch_size=1, shuffle=False,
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
    rng = random.Random(0)
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            gstep = done + step
            assert int(idx) == int(run_idxs[step])
            frame_dev = int(idx) in dev_idx
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks()
            BM.clear_quant()
            out_full = model(batch["ego"])     # 原始推理：本脚本只用它取 feat（不评全传）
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
            def record(p, res, used, n, n_low, gtf):
                n_pred = int(res[1].shape[0]) if res[1] is not None else 0
                seg = {}
                for th in (0.3, 0.5, 0.7):
                    n0 = len(stats[p][th]["tp"])
                    f0 = len(stats[p][th]["fp"])
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    assert len(stats[p][th]["tp"]) - n0 == n_pred
                    assert len(stats[p][th]["fp"]) - f0 == n_pred, "fp 增量与预测框数不符"
                    seg[th] = (n0, len(stats[p][th]["tp"]))
                info[p].append({"take": n, "used": int(used), "n_low": n_low,
                                "dev": bool(frame_dev), "gt": int(gtf.shape[0]), "seg": seg})

            for B in budgets:
                plans = {"U1": fill_u1(ranked, cache, B)}
                for k in kheads:
                    plans[f"K{k}_S3"] = fill_s3(ranked, cache, B, k)
                    plans[f"K{k}_T1"] = fill_two(ranked, cache, B, "ratio", k)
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
                    assert used == sum(b for _, _, b in sel) and used <= B
                    assert n == int(km[1:].sum())
                    res = run(batch, tm, km)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    record(f"{name}_B{B//1024}K", res, used, n, n_low, gtf)

            if (gstep + 1) % 50 == 0:
                # 原子写：先写 .tmp 再 os.replace，避免写盘瞬间被杀留下截断文件（Gemini 审出）
                with open(partial + ".tmp", "wb") as fh:
                    pickle.dump({"fp": FP, "done": gstep + 1,
                                 "stats": stats, "info": info}, fh)
                os.replace(partial + ".tmp", partial)
                print(f"  [ckpt] 已落盘 {gstep + 1}/{len(idxs)}", flush=True)

            nrun = gstep + 1 - done
            if (gstep + 1) % 10 == 0:
                el = time.time() - t0
                print(f"  {gstep+1}/{len(idxs)} {el/max(1, nrun):.2f}s/帧 剩余 "
                      f"{(len(idxs)-gstep-1)*el/max(1, nrun)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)
    with open(partial + ".tmp", "wb") as fh:      # 先写最终断点（done=全量），再落结果
        pickle.dump({"fp": FP, "done": len(idxs), "stats": stats, "info": info}, fh)
    os.replace(partial + ".tmp", partial)

    report, sub = {}, {}
    for p in pols:
        it = info[p]
        assert it, f"{p} 没有任何帧结果"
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
            sp = f"/root/ckpt/khead_sub/{tag}_{p}"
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
                   "schemes": schemes, "full": args.full, "kheads": kheads, "results": report, "split": sub},
                  fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "is_dev": is_dev.tolist(), "stats": stats, "info": info}, fh)
    if not args.keep_partial and os.path.exists(partial):
        os.remove(partial)          # 跑完即删：否则下次同命令重跑会从旧断点续、重复累加最后一段（GPT 审出）
        print("已清理断点文件（跑完）", flush=True)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
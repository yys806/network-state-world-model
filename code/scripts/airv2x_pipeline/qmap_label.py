#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.4.0：3×3 组块的边际价值标签（第 1 段·造标签）

目的：质 2.1.11 在 24 帧上发现「单块不可测、3×3 组才可测」，但样本太小且无 CI。
本脚本在 1223 帧全量上复现该粒度阶梯，并直接产出**边际价值标签**。

设计：
  基线 = S3 在 180 KB 下的子集（前 K 块 τ=0.05、其余 τ=0.20、装不下即停）。
  干预 = 把某个 3×3（块网格 3×3，即 72×72 特征格）区域内的**所有已选块**从子集里移除，
        剩余预算不重新填装 —— 只测「删掉它」的纯效应，不混入「补别的进来」。
  抽样 = 每帧按 3×3 组的能量（组内块能量均值）分成低/中/高三段，各取 1 组。

  只记录「组内至少 1 块被选中」的样本，否则删除无效应、不是有效标签。

输出（每帧每组）：能量、块网格位置、被删块数、删除前后的 tp/fp/gt（按 0.3/0.5/0.7），
由下游统一算 ΔAP 与分位统计。**本脚本不自己解释结论，只造标签。**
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

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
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
    ap.add_argument("--dev", action="store_true", help="切回 136 调参帧")
    ap.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 帧（自检用）")
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--budgets", default="184320")
    ap.add_argument("--out", default="/home/ubuntu/ckpt/qmap_label.json")
    ap.add_argument("--pickle", default="/home/ubuntu/ckpt/qmap_label_tpfp.pkl")
    ap.add_argument("--khead", type=int, default=20)
    ap.add_argument("--group", type=int, default=3, help="组块边长（块网格单位），3 即 3×3")
    ap.add_argument("--npick", type=int, default=8, help="每预算帧抽多少组做删除（从有效组里按能量等距取）")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    # 策略：(名字, 填装函数)，填装函数接收 ranked, cache, B，返回 [(l,bh,bw,tau,b)]
    K_HEAD, TAU_HEAD, TAU_TAIL, HEAD_SHARE = args.khead, 0.05, 0.20, 0.5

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

    NPICK = args.npick
    schemes = ["BASE"] + [f"DEL_G{i:02d}" for i in range(NPICK)]
    pols = [f"{name}_B{B//1024}K" for name in schemes for B in budgets]
    assert len(set(pols)) == len(pols), "预算落在同一 KB 桶导致策略名碰撞"
    budget_of = {f"{name}_B{B//1024}K": B for name in schemes for B in budgets}

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    BM.install()

    all_idx = list(range(0, len(ds), args.stride))
    assert len(ds) == 1223, f"数据集应为 1223 帧，实际 {len(ds)}（防跑在残缺子集上）"
    dev_idx = set(all_idx[:136])
    assert len(dev_idx) == 136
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
    rng = random.Random(0)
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
            # ---- 3×3 组块划分与能量排序（第 1 段：造边际价值标签）----
            gh = gw = args.group
            groups = {}
            for r in ranked:
                e, l, bh, bw, blk = r
                gid = (l, bh // gh, bw // gw)
                groups.setdefault(gid, []).append(r)
            gstat = sorted(((float(np.mean([x[0] for x in blks])), gid, blks)
                            for gid, blks in groups.items()), key=lambda t: -t[0])
            # 注意：picks 不能在这里定。S3 每帧只选 ~36 块（全量 450 块的前 8%），
            # 若按全量能量分位抽 MID/LOW，组内几乎必然没有已选块，删了等于没删、ΔAP 恒 0
            # （Gemini 2026-11-30 审出）。必须先算出 sel_base，再只在 in_base>=1 的组里抽。

            def record(p, res, used, n, n_low, gtf, extra=None):
                n_pred = int(res[1].shape[0]) if res[1] is not None else 0
                seg = {}
                for th in (0.3, 0.5, 0.7):
                    n0 = len(stats[p][th]["tp"])
                    f0 = len(stats[p][th]["fp"])
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                    assert len(stats[p][th]["tp"]) - n0 == n_pred
                    assert len(stats[p][th]["fp"]) - f0 == n_pred
                    seg[th] = (n0, len(stats[p][th]["tp"]))
                rec = {"take": n, "used": int(used), "n_low": n_low,
                       "dev": bool(frame_dev), "gt": int(gtf.shape[0]), "seg": seg}
                if extra:
                    rec.update(extra)
                info[p].append(rec)

            for B in budgets:
                sel_base = fill_s3(ranked, cache, B)
                assert sel_base, "基线子集为空（静默失效）"
                base_keys = {(x[0][1], x[0][2], x[0][3]) for x in sel_base}
                used_base = sum(b for _, _, b in sel_base)
                # 🔴 2026-12-01 修正（Gemini 4 Neon 实锤）：原写法 valid=gstat 让 7/8 槽位落在
                # in_base==0 的组上（5 帧自检实测 DEL_G01~G07 全部 == BASE 11.3122，只有 G00 真删），
                # 等于把基线复制 7 遍。改为：主抽非空组（每帧有真实删除效应），另留 1 个空组作负样本。
                nonempty = [g for g in gstat if any((x[1], x[2], x[3]) in base_keys for x in g[2])]
                empty = [g for g in gstat if g not in nonempty]
                valid = nonempty if nonempty else gstat
                print(f"  [抽样] 非空组 {len(nonempty)} / 空组 {len(empty)} "
                      f"→ 从{'非空' if nonempty else '全部'}组里取 {min(NPICK, len(valid))}", flush=True)
                n_v = len(valid)
                js = []
                if n_v == 0:
                    js = [None] * NPICK
                else:
                    for i in range(NPICK):
                        js.append(min(n_v - 1, int(round(i * (n_v - 1) / max(1, NPICK - 1)))))
                    seen, js2 = set(), []
                    for j in js:
                        if j is None or j in seen:
                            js2.append(None)      # 有效组不足 NPICK 时留空，下游按 deleted=0 处理
                        else:
                            seen.add(j)
                            js2.append(j)
                    js = js2
                cmn = {"frame_id": int(idx), "base_used": int(used_base),
                       "base_blocks": len(sel_base), "n_groups": n_v}
                _EMPTY = {"deleted": 0, "del_bytes": 0, "g_energy": 0.0, "gid": "",
                          "in_base": 0, "valid": 0, "grow": -1, "gcol": -1,
                          "n_blocks_in_group": 0, "g_energy_del": 0.0, "g_energy_max": 0.0,
                          "g_energy_std": 0.0, "del_n_head": 0, "del_n_tail": 0,
                          "rank_mean_pct": -1.0, "rank_min_pct": -1.0}
                plans = {"BASE": (sel_base, {**cmn, **_EMPTY})}
                for i, j in enumerate(js):
                    tag = f"DEL_G{i:02d}"
                    if j is None:
                        plans[tag] = (sel_base, {**cmn, **_EMPTY})
                        continue
                    ge, gid, blks = valid[j]
                    gkeys = {(x[1], x[2], x[3]) for x in blks}
                    sel_mod = [x for x in sel_base if (x[0][1], x[0][2], x[0][3]) not in gkeys]
                    used_mod = sum(b for _, _, b in sel_mod)
                    in_b = len(gkeys & base_keys)
                    # ===== 2026-12-01 补元数据（Gemini 4 Neon 清单）：训 g 的关键输入 =====
                    del_blks = [x for x in sel_base
                                if (x[0][1], x[0][2], x[0][3]) in gkeys]   # 真正被删的块
                    d_en = [x[0][0] for x in del_blks]
                    all_en = [x[0] for x in blks]
                    _rank = {r[1:4]: i for i, r in enumerate(ranked)}
                    _rp = [(_rank.get((x[0][1], x[0][2], x[0][3]), -1) / max(1, len(ranked)))
                           for x in del_blks if _rank.get((x[0][1], x[0][2], x[0][3]), -1) >= 0]
                    _d_head = sum(1 for _, tau, _ in del_blks if tau == TAU_HEAD)
                    plans[tag] = (sel_mod, {**cmn, "deleted": len(sel_base) - len(sel_mod),
                                            "del_bytes": int(used_base - used_mod),
                                            "g_energy": float(ge), "gid": str(gid),
                                            "in_base": in_b, "valid": int(in_b >= 1),
                                            # --- 新字段 ---
                                            "grow": int(gid[1]), "gcol": int(gid[2]),
                                            "n_blocks_in_group": len(blks),
                                            "g_energy_del": float(np.mean(d_en)) if d_en else 0.0,
                                            "g_energy_max": float(max(all_en)) if all_en else 0.0,
                                            "g_energy_std": float(np.std(all_en)) if all_en else 0.0,
                                            "del_n_head": int(_d_head),
                                            "del_n_tail": int(len(del_blks) - _d_head),
                                            "rank_mean_pct": float(np.mean(_rp)) if _rp else -1.0,
                                            "rank_min_pct": float(min(_rp)) if _rp else -1.0})
                base_res, base_gtf = None, None
                for name, (sel, extra) in plans.items():
                    if name != "BASE" and extra["deleted"] == 0 and base_res is not None:
                        # 空删：子集与基线相同，直接复用基线结果，不浪费一次前向
                        record(f"{name}_B{B//1024}K", base_res, sum(b for _, _, b in sel), len(sel),
                               sum(1 for _, tau, _ in sel if tau == TAU_HEAD), base_gtf, extra)
                        continue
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
                    if name == "BASE":
                        assert n > 0, "基线块数为 0（静默失效）"
                    assert used == sum(b for _, _, b in sel) and used <= B, name
                    if name != "BASE":
                        assert extra["deleted"] == extra["in_base"], (name, extra)
                    assert n == int(km[1:].sum()), name
                    res = run(batch, tm, km)
                    gtf = res[4] if len(res) >= 5 else res[3]
                    if name == "BASE":
                        base_res, base_gtf = res, gtf
                    record(f"{name}_B{B//1024}K", res, used, n, n_low, gtf, extra)

            if (step + 1) % 10 == 0:
                el = time.time() - t0
                print(f"  {step+1}/{len(idxs)} {el/(step+1):.2f}s/帧 剩余 "
                      f"{(len(idxs)-step-1)*el/(step+1)/60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {len(idxs)} 帧，{el:.0f}s", flush=True)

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
            sp = f"/home/ubuntu/ckpt/s3v_sub/{tag}_{p}"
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
                   "schemes": schemes, "dev": args.dev, "results": report, "split": sub},
                  fh, ensure_ascii=False, indent=1)
    with open(args.pickle, "wb") as fh:
        pickle.dump({"idxs": idxs, "is_dev": is_dev.tolist(), "stats": stats, "info": info}, fh)
    print(f"\n结果: {args.out}\n逐帧计数: {args.pickle}")


if __name__ == "__main__":
    main()
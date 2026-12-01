#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.3.3：帧级 paired bootstrap 置信区间（纯分析，不重跑推理）

输入：/root/ckpt/s3v_tpfp.pkl（s3_verify.py 产出，含逐帧 tp/fp/gt 段与 seg 索引）
输出：/root/ckpt/bootstrap_ci.json

方法：
- 单帧 bootstrap（有放回重采样 1223 帧），paired：同一次重采样同时算所有策略
- 块 bootstrap（25 帧一块，共 ceil(1223/25) 块）
- AP 计算严格复刻 OpenCOOD calculate_ap + voc_ap（按 tp/fp 追加顺序累计，非全局排序）
"""
import json
import pickle

import numpy as np

PKL = "D:/hermes-yan/projects/PIJWM/results/2.3.3-artifacts/s3v233.pkl"
OUT = "D:/hermes-yan/projects/PIJWM/results/2.3.3-artifacts/bootstrap_ci.json"
N_BOOT = 1000
THS = (0.3, 0.5, 0.7)
BLOCK = 25


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    # 向量化替代逐点循环（等价于从后往前取 running max），快两个数量级
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def calc_ap(tp, fp, gt):
    if gt <= 0 or len(tp) == 0:
        return 0.0
    tp = np.cumsum(np.asarray(tp, dtype=np.float64))
    fp = np.cumsum(np.asarray(fp, dtype=np.float64))
    rec = tp / gt
    den = fp + tp
    prec = np.where(den > 0, tp / np.maximum(den, 1e-12), 0.0)
    return voc_ap(rec, prec)


def main():
    d = pickle.load(open(PKL, "rb"))
    stats, info = d["stats"], d["info"]
    idxs = d["idxs"]
    n = len(idxs)
    pols = list(stats.keys())

    # 预展开：每策略每阈值 → (长数组, 每帧段长, 每帧 gt)
    flat = {}
    for p in pols:
        gts = np.array([it["gt"] for it in info[p]], dtype=np.float64)
        flat[p] = {"gt": gts}
        for th in THS:
            segs = [it["seg"][th] for it in info[p]]
            lens = np.array([b - a for a, b in segs], dtype=np.int64)
            off = np.concatenate(([0], np.cumsum(lens)))
            tp_all = np.asarray(stats[p][th]["tp"], dtype=np.float64)
            fp_all = np.asarray(stats[p][th]["fp"], dtype=np.float64)
            assert len(tp_all) == off[-1], (p, th, len(tp_all), off[-1])
            flat[p][th] = {"tp": tp_all, "fp": fp_all, "lens": lens, "off": off}

    def ap_for(p, th, counts):
        """counts[i] = 第 i 帧被采样几次；按帧号顺序重复，拼 tp/fp 后算 AP"""
        f = flat[p][th]
        if counts.sum() == 0:
            return 0.0
        # counts[i] = 第 i 帧被采样次数；展开到框级：每个框重复 counts[它的帧] 次
        box_counts = np.repeat(counts, f["lens"])
        idx = np.repeat(np.arange(f["off"][-1]), box_counts)
        tp = f["tp"][idx]
        fp = f["fp"][idx]
        gt = float((flat[p]["gt"] * counts).sum())
        return calc_ap(tp, fp, gt)

    rng = np.random.default_rng(20261129)
    res = {"n_boot": N_BOOT, "n_frames": n, "point": {}, "frame_boot": {}, "block_boot": {},
           "paired_vs_U1": {}, "paired_vs_U1_block": {}}

    # 点估计
    ones = np.ones(n, dtype=np.int64)
    for p in pols:
        res["point"][p] = {str(th): round(ap_for(p, th, ones) * 100, 4) for th in THS}

    # 单帧 bootstrap
    fb = {p: {th: [] for th in THS} for p in pols}
    # 块 bootstrap
    nblk = (n + BLOCK - 1) // BLOCK
    blk_of = np.arange(n) // BLOCK
    bb = {p: {th: [] for th in THS} for p in pols}

    for _ in range(N_BOOT):
        # --- 单帧 ---
        samp = rng.integers(0, n, n)
        counts = np.bincount(samp, minlength=n)
        for p in pols:
            for th in THS:
                fb[p][th].append(ap_for(p, th, counts))
        # --- 块 ---
        bsel = rng.integers(0, nblk, nblk)
        bcounts = np.bincount(bsel, minlength=nblk)
        fcounts = bcounts[blk_of]
        for p in pols:
            for th in THS:
                bb[p][th].append(ap_for(p, th, fcounts))

    for p in pols:
        res["frame_boot"][p], res["block_boot"][p] = {}, {}
        for th in THS:
            a = np.array(fb[p][th]) * 100
            b = np.array(bb[p][th]) * 100
            res["frame_boot"][p][str(th)] = {
                "mean": round(float(a.mean()), 3),
                "lo": round(float(np.percentile(a, 2.5)), 3),
                "hi": round(float(np.percentile(a, 97.5)), 3)}
            res["block_boot"][p][str(th)] = {
                "mean": round(float(b.mean()), 3),
                "lo": round(float(np.percentile(b, 2.5)), 3),
                "hi": round(float(np.percentile(b, 97.5)), 3)}

    # 配对差：每个策略相对 U1 与 S3（同一次重采样，故为配对）
    for ref_name, tag, store in (("U1", "paired_vs_U1", fb), ("S3", "paired_vs_S3", fb),
                                 ("F_int8", "paired_vs_Fint8", fb),
                                 ("U1", "paired_vs_U1_block", bb)):
        res[tag] = {}
        for p in pols:
            if p.startswith(ref_name) or p.startswith("F_"):
                continue
            if ref_name in ("F_int8", "F_fp32"):
                ref = ref_name
            else:
                ref = f"{ref_name}_" + p.split("_", 1)[1]
            if ref not in store or p not in store:
                continue
            res[tag][p] = {}
            for th in THS:
                diff = (np.array(store[p][th]) - np.array(store[ref][th])) * 100
                res[tag][p][str(th)] = {
                    "mean": round(float(diff.mean()), 3),
                    "lo": round(float(np.percentile(diff, 2.5)), 3),
                    "hi": round(float(np.percentile(diff, 97.5)), 3),
                    "p_gt0": round(float((diff > 0).mean()), 4)}

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("写入", OUT)
    for p in pols:
        print(p, "point", res["point"][p], "frameCI", res["frame_boot"][p]["0.5"])
    for p, v in res["paired_vs_U1"].items():
        print("Δ", p, v)


if __name__ == "__main__":
    main()

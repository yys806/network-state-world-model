# -*- coding: utf-8 -*-
"""PIJWM 1.0.3 配对 bootstrap：给 ΔAP 出 95% 置信区间。

按 GPT 2026-11-22 定的证据门槛：
  固定模型/融合/测试样本 → 匹配实际字节数 → 按场景或序列做配对 bootstrap
  → 重算 AP → 报 ΔAP 的 95% CI，下界 > 0 才算支持主张。

重采样单位 = **帧**（本实验只有一个场景 12 帧，帧是唯一的独立单位）。
每次重采样后**重新汇总**（不是把逐帧 AP 求平均）——GPT 明确要求这一点。

AP 计算完全复刻官方 eval_utils_airv2x：voc_ap + 原地 cumsum + global_sort=False。

用法：
  python pijwm_bootstrap.py --in phaseB_v3_12f.json --ref blind --thr 0.5 --n 5000
"""
import argparse
import json
import os
import random
import sys

THRS = [0.3, 0.5, 0.7]


def voc_ap(rec, prec):
    """官方实现的逐字复刻（eval_utils_airv2x.py:19-42）。"""
    rec.insert(0, 0.0)
    rec.append(1.0)
    mrec = rec[:]
    prec.insert(0, 0.0)
    prec.append(0.0)
    mpre = prec[:]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i_list = [i for i in range(1, len(mrec)) if mrec[i] != mrec[i - 1]]
    ap = 0.0
    for i in i_list:
        ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def ap_from_frames(frames_stat):
    """把一个帧列表的 fp/tp/gt 汇总后算 AP。

    frames_stat: [{fp, tp, score, gt}, ...]
    global_sort_detections=False → 按帧顺序拼接，原地 cumsum。
    """
    fp, tp = [], []
    gt_total = 0
    for f in frames_stat:
        fp.extend(f["fp"])
        tp.extend(f["tp"])
        gt_total += f["gt"]
    if gt_total == 0:
        return 0.0
    cum = 0
    for i, v in enumerate(fp):
        fp[i] += cum
        cum += v
    cum = 0
    for i, v in enumerate(tp):
        tp[i] += cum
        cum += v
    rec = [t / gt_total for t in tp]
    prec = [(t / (f + t) if (f + t) > 0 else 0.0) for f, t in zip(fp, tp)]
    return voc_ap(rec, prec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--ref", default="blind", help="参考策略名（前缀）")
    ap.add_argument("--ref-key", default="",
                    help="显式指定参考键（如 blind|180000），优先于 --ref")
    ap.add_argument("--pairs", default="",
                    help="显式配对，逗号分隔 a:b（如 value|180000:blind|180000）")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = json.load(open(a.infile, encoding="utf-8"))
    per = d.get("per_frame")
    if not per:
        sys.exit("输入缺 per_frame —— 需要先跑带逐帧落盘的 Phase B")

    tkey = str(a.thr)
    # 只保留有逐帧记录的键
    keys = [k for k in per if per[k].get(tkey)]
    if not keys:
        sys.exit(f"没有阈值 {tkey} 的逐帧数据")

    # 对齐帧集合（所有键应相同）
    frame_ids = [f["frame"] for f in per[keys[0]][tkey]]
    n_frames = len(frame_ids)
    print(f"帧数 {n_frames}；阈值 {a.thr}；键 {len(keys)}；重采样 {a.n} 次")

    # 每个键 → 按帧下标索引
    idx = {}
    full = {}
    for k in keys:
        rows = per[k][tkey]
        assert len(rows) == n_frames, f"{k} 帧数不一致"
        idx[k] = rows
        full[k] = ap_from_frames(rows)

    print("\n=== 全样本 AP（点估计）===")
    for k in sorted(full):
        print(f"  {k:>20}  {full[k]:.6f}")

    ref_keys = [k for k in keys if k.split("|")[0] == a.ref]
    if a.ref_key:
        if a.ref_key not in keys:
            sys.exit(f"参考键 {a.ref_key} 不在数据里")
        ref_key = a.ref_key
    elif ref_keys:
        ref_key = sorted(ref_keys, key=lambda s: int(s.split("|")[1]))[0]
    else:
        sys.exit(f"找不到参考策略 {a.ref}")

    # 显式配对：只算这些
    pair_list = []
    if a.pairs:
        for pr in a.pairs.split(","):
            x, y = pr.split(":")
            if x not in keys or y not in keys:
                print(f"  [跳过] {pr} 有键不存在")
                continue
            pair_list.append((x, y))
        print(f"\n显式配对 {len(pair_list)} 组")
    else:
        pair_list = [(k, ref_key) for k in keys if k != ref_key]

    rng = random.Random(a.seed)
    boots = {k: [] for k in keys}
    for _ in range(a.n):
        pick = [rng.randrange(n_frames) for _ in range(n_frames)]
        for k in keys:
            sub = [idx[k][i] for i in pick]
            boots[k].append(ap_from_frames(sub))

    def pct(xs, q):
        s = sorted(xs)
        i = min(max(int(q * (len(s) - 1)), 0), len(s) - 1)
        return s[i]

    out = {"n_frames": n_frames, "n_boot": a.n, "thr": a.thr,
           "reference": ref_key, "point": full, "pairs": {}}
    print(f"\n=== 配对 ΔAP（配对 bootstrap，{a.n} 次）===")
    print(f"{'对比（后者为基准）':>34} {'点估计Δ':>10} {'CI下限':>9} {'CI上限':>9} {'判读':>10}")
    print("-" * 78)
    for x, y in pair_list:
        ds = [boots[x][i] - boots[y][i] for i in range(a.n)]
        lo, hi = pct(ds, 0.025), pct(ds, 0.975)
        pd_ = full[x] - full[y]
        if lo > 0:
            verdict = "显著更好"
        elif hi < 0:
            verdict = "显著更差"
        else:
            verdict = "不显著"
        out["pairs"][f"{x}:{y}"] = {
            "delta_point": round(pd_, 6), "ci_lo": round(lo, 6),
            "ci_hi": round(hi, 6), "verdict": verdict,
            "mean_boot_delta": round(sum(ds) / len(ds), 6)}
        print(f"{x + ' − ' + y:>34} {pd_:>+10.4f} {lo:>+9.4f} {hi:>+9.4f} {verdict:>10}")

    outp = a.out or a.infile.replace(".json", f"_boot_thr{a.thr}.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写 {outp}")


if __name__ == "__main__":
    main()

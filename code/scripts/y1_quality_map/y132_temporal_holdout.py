#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.2 / Y1.5.1：判决性诊断——同场景不同时段外推。

预注册：record/3.2.2-Y151--判决性诊断-同场景跨时段.md（判据跑前锁死）

## 要切开什么
训练用场景 A 后段（140–239），分别测：
  ① 场景 A 前段（40–139）——同一场景、同一台车、同一天，只是早了 100 帧
  ② 场景 B 12 帧——真正换了场景（前夜）
若 ① 也崩 → 是「单片段过拟合」；若 ① 正常而 ② 崩 → 是「真跨场景域偏移」。

## 已核实的数据事实（不是假设）
- m200v3_5layer.json **没有 budget 字段**，必须由 layer(20k/40k/60k/120k) 映射
- 训练集 140–239：3,867 行 / 100 帧 / 最大 k=42
- 早段 40–139：2,412 行 / 100 帧 / 最大 k=48（>42，故 n_max 必须统一取三者最大）
- 场景 B：1,437 行 / 12 帧

## 纪律
- mu/sd/emu/esd 只用训练集算
- 不重训、不调参、不看测试结果改模型
- 两个测试集用完全相同的协议与 n_max
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from run_paths import RESULTS, checked_output, run_directory

OLD = RESULTS / "s9v2/m200v3_5layer.json"
NEW = RESULTS / "s9v4/s1b_labels.json"
FEAT_A = RESULTS / "s9v4/y132_block_features.json"
LAB_B = RESULTS / "s9v4/s8_labels.json"
FEAT_B = RESULTS / "s9v4/y132_block_features_s8.json"

SRC_IDX = {"V": 0, "R": 1, "D": 2}
SRC_TAG = {0: "V", 1: "R", 2: "D"}
BUDGET = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
H, EPOCHS, LR, BATCH, DIM = 64, 220, 3e-3, 64, 11


class SetNet(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(dim, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * H + 2, H), nn.ReLU(),
                                  nn.Linear(H, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, mask, extra):
        h = self.phi(x) * mask.unsqueeze(-1)
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        pooled = torch.cat([h.sum(1), h.sum(1) / cnt,
                            h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values], dim=1)
        return self.head(torch.cat([pooled, extra], dim=1)).squeeze(-1)


def blocks(row, feats, use_pc=True):
    """11 维（默认）/ 7 维（--no-pc：源+能量+字节+空间，不需要点云特征表）。"""
    fk = str(row["frame"])
    if use_pc and fk not in feats:
        raise KeyError(f"帧 {fk} 不在特征表里（表内 {len(feats)} 帧）")
    out = []
    for s in row["slots"]:
        if not (0 <= s[2] < 5 and 0 <= s[3] < 15):
            raise ValueError(f"空间坐标越界，slot 语义可疑：{s}")
        i = SRC_IDX[str(s[0])]
        oh = [0.0, 0.0, 0.0]
        oh[i] = 1.0
        v = oh + [float(s[4]), float(s[5]), float(s[2]), float(s[3])]
        if use_pc:
            bid = int(s[2]) * 15 + int(s[3])
            v = v + [float(x) for x in feats[fk][SRC_TAG[i]][bid]]
        out.append(v)
    return np.array(out, float)


def load_rows(files, lo, hi):
    """按帧号闭区间取行；缺 budget 的用 layer 映射补。"""
    rows = []
    for f in files:
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            if not r.get("slots"):
                continue
            fr = int(r["frame"])
            if not (lo <= fr <= hi):
                continue
            r["frame"] = fr
            r["soft_f1"] = float(r["soft_f1"])
            if "budget" not in r:
                lay = str(r.get("layer"))
                if lay not in BUDGET:
                    raise KeyError(f"未知 layer={lay!r}，无法映射预算")
                r["budget"] = BUDGET[lay]
            rows.append(r)
    return rows


def pad(rows, feats, n_max, use_pc=True):
    dim = DIM if use_pc else 7
    X = np.zeros((len(rows), n_max, dim), np.float32)
    M = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r, feats, use_pc)
        if len(b) > n_max:
            raise ValueError(f"帧 {r['frame']} 块数 {len(b)} 超过统一 n_max {n_max}")
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n_max]
        Y[i] = r["soft_f1"]
    return X, M, E, Y


def evaluate(pred, y, fr, tag):
    """三项判据 + 零分块诊断。"""
    within = []
    for f in np.unique(fr):
        m = fr == f
        if np.ptp(pred[m]) == 0 or np.ptp(y[m]) == 0:
            continue
        within.append(float(spearmanr(pred[m], y[m]).statistic))
    xa = float(np.median(within)) if within else float("nan")
    xc = float(spearmanr(pred, y).statistic) if len(within) > 1 else float("nan")
    mae = float(np.abs(pred - y).mean())
    base = float(np.abs(y.mean() - y).mean())

    # 按帧聚类 bootstrap（成对比较「模型 vs 常数均值」，>0 表示模型更好）
    diff = np.abs(y.mean() - y) - np.abs(pred - y)
    frames = np.unique(fr)
    byf = {f: np.where(fr == f)[0] for f in frames}
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(3000):
        pick = rng.integers(0, len(frames), len(frames))
        idx = np.concatenate([byf[frames[p]] for p in pick])
        bs.append(float(diff[idx].mean()))
    lo, hi = np.percentile(bs, [2.5, 97.5])

    zero = y <= 1e-9
    pos = ~zero
    return {
        "标签": tag,
        "n": len(y), "帧数": int(len(frames)),
        "真值均值": round(float(y.mean()), 4),
        "预测均值": round(float(pred.mean()), 4),
        "预测标准差": round(float(pred.std()), 4),
        "Y_A_帧内相关中位": round(xa, 4),
        "Y_B_MAE": round(mae, 4),
        "Y_B_常数均值MAE": round(base, 4),
        "Y_B_配对差": round(float(diff.mean()), 4),
        "Y_B_配对CI95": [round(float(lo), 4), round(float(hi), 4)],
        "Y_C_跨帧相关": round(xc, 4),
        "判定": {
            "Y_A": bool(xa >= 0.60),
            "Y_B": bool(mae <= 0.08 and lo > 0),
            "Y_C": bool(xc >= 0.50),
        },
        "零分块": {
            "占比": round(float(zero.mean()), 4),
            "其上预测均值": round(float(pred[zero].mean()), 4) if zero.any() else None,
            "正真值块MAE": round(float(np.abs(pred[pos] - y[pos]).mean()), 4) if pos.any() else None,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="默认写入一个新的 Y1 运行目录")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pc", action="store_true", help="7 维对照（不需要点云特征表）")
    ap.add_argument("--clip", action="store_true", help="把测试特征裁到训练集[最小,最大]内，排除外推干扰")
    a = ap.parse_args()
    a.out = checked_output(a.out) if a.out else run_directory("temporal-holdout") / "temporal_holdout.json"
    torch.set_num_threads(2)

    use_pc = not a.no_pc
    DIM_USE = DIM if use_pc else 7
    feat_a = json.load(open(str(FEAT_A), encoding="utf-8")) if use_pc else {}
    feat_b = json.load(open(str(FEAT_B), encoding="utf-8")) if use_pc else {}

    train = load_rows([OLD, NEW], 140, 239)
    early = load_rows([OLD], 40, 139)
    cross = load_rows([LAB_B], 0, 10 ** 6)
    print(f"训练 140–239：{len(train)} 行 / {len({r['frame'] for r in train})} 帧")
    print(f"测试① 早段 40–139：{len(early)} 行 / {len({r['frame'] for r in early})} 帧")
    print(f"测试② 跨场景 B：{len(cross)} 行 / {len({r['frame'] for r in cross})} 帧")

    # ---- 统一 n_max（训练 ∪ 两个测试集）----
    k_tr = max(len(r["slots"]) for r in train)
    k_e = max(len(r["slots"]) for r in early)
    k_c = max(len(r["slots"]) for r in cross)
    n_max = max(k_tr, k_e, k_c)
    print(f"[n_max] 训练 {k_tr} / 早段 {k_e} / 跨场景 {k_c} → 统一取 {n_max}")

    Xt, Mt, Et, Yt = pad(train, feat_a, n_max, use_pc)
    Xe, Me, Ee, Ye = pad(early, feat_a, n_max, use_pc)
    Xc, Mc, Ec, Yc = pad(cross, feat_b, n_max, use_pc)

    if a.clip:
        lo_f = Xt.reshape(-1, DIM_USE).min(0)
        hi_f = Xt.reshape(-1, DIM_USE).max(0)
        n_clip = {}
        for nm_, XX in (("早段40-139", Xe), ("跨场景B", Xc)):
            flat = XX.reshape(-1, DIM_USE)
            n_clip[nm_] = int(((flat < lo_f) | (flat > hi_f)).any(1).sum())
            XX[:] = np.clip(XX, lo_f, hi_f)
        print(f"[裁剪] 把测试特征裁到训练范围；被裁到的块：{n_clip}")
    mu = Xt.reshape(-1, DIM_USE).mean(0)
    sd = Xt.reshape(-1, DIM_USE).std(0) + 1e-6
    emu, esd = Et.mean(0), Et.std(0) + 1e-6

    def prep(X, M, E):
        return (torch.from_numpy((X - mu) / sd), torch.from_numpy(M),
                torch.from_numpy((E - emu) / esd))

    xt, mt, et = prep(Xt, Mt, Et)
    yt = torch.from_numpy(Yt)

    torch.manual_seed(a.seed)
    net = SetNet(DIM_USE)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    lossf = nn.MSELoss()
    n = len(train)
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        tr_mae = float(np.abs(net(xt, mt, et).numpy() - Yt).mean())
    print(f"[健全性] 训练集样本内 MAE {tr_mae:.4f}（不作判据）")

    out = {"task": "3.2.2 / Y1.5.1", "seed": a.seed, "n_max": n_max, "block_dim": DIM_USE,
           "clip_to_train_range": bool(a.clip),
           "train_frames": "140-239", "train_rows": len(train),
           "train_insample_mae": round(tr_mae, 4), "results": {}}

    for tag, (X, M, E, Y) in {"早段40-139": (Xe, Me, Ee, Ye),
                              "跨场景B": (Xc, Mc, Ec, Yc)}.items():
        x, m, e = prep(X, M, E)
        with torch.no_grad():
            pred = net(x, m, e).numpy()
        if not np.isfinite(pred).all():
            raise SystemExit(f"[失败] {tag} 预测含 NaN/Inf")
        fr = np.array([r["frame"] for r in (early if tag.startswith("早段") else cross)])
        out["results"][tag] = evaluate(pred, Y.astype(float), fr, tag)
        print(f"\n=== {tag} ===")
        print(json.dumps(out["results"][tag], ensure_ascii=False, indent=2))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n已写 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

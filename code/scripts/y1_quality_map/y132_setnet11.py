#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-E：11 维块特征版集合网（7 维原特征 + 4 维点云特征）。

## 与 y1_setnet.py 的唯一差别

`blocks()` 从 7 维扩到 11 维，多出：
    n_pts       块内总点数
    z_span      点云高度跨度（p95−p5）
    z_high_frac 高于地面 −1.55 m 的点占比
    density     点数 ÷ 块内非空体素数

数据来自 `results/s9v4/y132_block_features.json`（100 帧 140–239，
由 y132_block_features.py 在云端 3080 Ti 上提取，0 点云/0 标注的纯统计量）。

## 为什么另开一个脚本

`y1_setnet.py` 的 7 维结果是已入档基线（`3.0.4`：帧内 0.7965 / MAE 0.0717 /
跨帧 0.6691 / 每 k 段 0.0836·0.0858）。**不改它，保证旧结果可复现。**

## 口径（不变）

只报四条纯准确度判据，不与任何基线比高低（C45/C49）。
切分：连续帧五折，训练和留出帧之间保留五帧隔离带，生成折外预测。默认 3 种子。

用法：
  python y132_setnet11.py            # 5 折 × 3 种子
  python y132_setnet11.py --seeds 1  # 单种子快跑
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from frame_splits import blocked_folds
from run_paths import RESULTS, checked_output, run_directory

OLD = RESULTS / "s9v2/m200v3_5layer.json"
NEW = RESULTS / "s9v4/s1b_labels.json"
FEAT = RESULTS / "s9v4/y132_block_features.json"
CONTEXT = RESULTS / "s9v3/frame_ctx.json"
FEATS = None
SRC_IDX = {"V": 0, "R": 1, "D": 2}
SRC_TAG = {0: "V", 1: "R", 2: "D"}
BUDGET = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
H = 64
EPOCHS = 220
LR = 3e-3
BATCH = 64
DIM = 11


def point_features():
    global FEATS
    if FEATS is None:
        FEATS = json.loads(FEAT.read_text(encoding="utf-8"))
    return FEATS


def load():
    context = json.loads(CONTEXT.read_text(encoding="utf-8"))["rows"]
    features = point_features()
    rows = []
    for src in (OLD, NEW):
        d = json.load(open(src, encoding="utf-8"))
        for r in d["rows"]:
            if not r.get("slots"):
                continue
            f = int(r["frame"])
            if str(f) not in context:
                continue
            if str(f) not in features:
                continue        # 没有点云特征的帧不进（不用 0 填充，防引入虚假信号）
            r["frame"] = f
            r["soft_f1"] = float(r["soft_f1"])
            if "budget" not in r:
                r["budget"] = BUDGET[str(r["layer"])]
            rows.append(r)
    return rows


def blocks(row, use_pc=True, drop=(), energy_fn=None, mode="off"):
    """每块 11 维（默认）/ 15 维（mode="aug"：绝对值+帧内分位双给）/ 7 维（use_pc=False）。

    🔴 slot 六元组语义：s[0]=源类型 s[1]=源行号 s[2]=空间行 s[3]=空间列 s[4]=能量 s[5]=字节
    空间坐标必须取 s[2]/s[3]（见 2.8.9 与 C52）。
    点云特征按 (帧, 源标签, 块号) 查表，块号 = s[2]*15 + s[3]。
    """
    fk = str(row["frame"])
    out = []
    for s in row["slots"]:
        if not (0 <= s[2] < 5 and 0 <= s[3] < 15):
            raise ValueError(f"空间坐标越界，slot 语义可疑：{s}")
        src_i = SRC_IDX[str(s[0])]
        oh = [0.0, 0.0, 0.0]
        oh[src_i] = 1.0
        e_raw = float(s[4])
        e_pct = None
        if energy_fn is not None:
            fn = energy_fn.get(int(row["frame"]))
            if fn is not None:
                e_pct = fn(e_raw)
        base = oh + [(e_pct if (mode == "replace" and e_pct is not None) else e_raw),
                     float(s[5]), float(s[2]), float(s[3])]
        if use_pc:
            bid = int(s[2]) * 15 + int(s[3])
            pc = point_features()[fk][SRC_TAG[src_i]][bid]
            keep = [float(x) for i, x in enumerate(pc) if i not in drop]
            base = base + keep
        if mode == "aug" and e_pct is not None:
            base.append(e_pct)
        out.append(base)
    return np.array(out, float)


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
                            h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values],
                           dim=1)
        return self.head(torch.cat([pooled, extra], dim=1)).squeeze(-1)


def pad(rows, use_pc=True, drop=(), energy_fn=None, mode="off"):
    n = max(len(blocks(r, use_pc, drop)) for r in rows)
    if mode == "aug":
        dim = 15
    else:
        dim = (DIM - len(drop)) if use_pc else 7
    X = np.zeros((len(rows), n, dim), np.float32)
    M = np.zeros((len(rows), n), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r, use_pc, drop, energy_fn, mode)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n]
        Y[i] = r["soft_f1"]
    return X, M, E, Y


def metrics(rows, pred):
    from scipy.stats import spearmanr

    y = np.array([r["soft_f1"] for r in rows], float)
    fr = np.array([r["frame"] for r in rows])
    k = np.array([len(r["slots"]) for r in rows])
    err = np.abs(pred - y)
    within = []
    for f in np.unique(fr):
        m = fr == f
        if np.ptp(pred[m]) == 0 or np.ptp(y[m]) == 0:
            continue
        within.append(spearmanr(pred[m], y[m]).statistic)
    cross = spearmanr(pred, y).statistic if len(within) > 1 else float("nan")
    by_k = {int(kk): float(err[k == kk].mean()) for kk in np.unique(k) if (k == kk).sum() >= 3}
    # 🔴 按权威区间口径（3.0.4 用 k≤4 / 5–9 / 10–19 / k≥20），样本加权，不按单 k 平均
    segs = {"k≤4": k <= 4, "5–9": (k >= 5) & (k <= 9),
            "10–19": (k >= 10) & (k <= 19), "k≥20": k >= 20}
    by_seg = {}
    for name, m in segs.items():
        if m.sum() > 0:
            by_seg[name] = {"n": int(m.sum()), "mae": round(float(err[m].mean()), 4)}
    return {
        "GA_frame_spearman_median": round(float(np.median(within)), 4),
        "GB_mae": round(float(err.mean()), 4),
        "GC_cross_frame_spearman": round(float(cross), 4),
        "GD_mae_by_k": {str(a): round(b, 4) for a, b in sorted(by_k.items())},
        "GD_mae_by_seg": by_seg,
        "GD_worst_seg": max(v["mae"] for v in by_seg.values()) if by_seg else None,
        "GD_worst_k": max(by_k.values()) if by_k else None,
    }


def main():
    global FEATS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", help="默认写入一个新的 Y1 运行目录")
    ap.add_argument("--no-pc", action="store_true", help="对照：只用 7 维（不含点云特征）")
    ap.add_argument("--drop", default="", help="删掉哪些点云特征，逗号分隔：npts,zspan,zhigh,density")
    ap.add_argument("--norm", action="store_true", help="3.2.0：块特征帧内分位替换（跑 G-1/G-2 护栏）")
    ap.add_argument("--aug", action="store_true", help="3.2.1：绝对值+帧内分位双给（15 维护栏）")
    ap.add_argument("--robust", action="store_true", help="3.2.3：训练期输入稳健化（log+中位/IQR+裁分位）")
    a = ap.parse_args()
    a.out = checked_output(a.out) if a.out else run_directory("setnet11") / "u_setnet11.json"
    torch.set_num_threads(2)          # 低资源：2 线程

    rows = load()
    use_pc = not a.no_pc
    IDX = {"npts": 0, "zspan": 1, "zhigh": 2, "density": 3}
    drop = tuple(sorted(IDX[k.strip()] for k in a.drop.split(",") if k.strip()))
    efn = None
    mode = "off"
    if a.aug:
        from y132_norm import build_pc_aug, build_energy_norm, check_range_aug
        FEATS = build_pc_aug(point_features())
        efn = build_energy_norm(rows)
        bad = check_range_aug(FEATS)
        if bad:
            raise SystemExit(f"[K2 失败] 分位列超出 [0,1]：{bad} 处")
        mode = "aug"
        print(f"[双给] 绝对值+帧内分位 → 15 维（{len(FEATS)} 帧）；K2 通过")
    elif a.norm:
        from y132_norm import build_pc_norm, build_energy_norm, check_range
        FEATS = build_pc_norm(point_features())
        efn = build_energy_norm(rows)
        bad = check_range(FEATS)
        if bad:
            raise SystemExit(f"[K2 失败] 归一化后超出 [0,1]：{bad} 处")
        print(f"[归一化] 帧内分位已应用（{len(FEATS)} 帧）；K2 范围检查通过")
    X, M, E, Y = pad(rows, use_pc, drop, efn, mode)
    print(f"样本 {len(rows)} 条，帧 {len({r['frame'] for r in rows})}，块维 {X.shape[-1]}（use_pc={use_pc}）")
    g = np.array([r["frame"] for r in rows])

    # 🔴 必须用 blocked CV（连续帧块 + 5 帧隔离带），与 3.0.4 权威基线同一套切分。
    # 2026-12-13 21:10 踩过：第一版用普通 GroupKFold，相邻帧高度相似 → 泄漏，
    # MAE 假降到 0.0279（真值应为 0.07 量级），不能拿来比较。
    folds = blocked_folds(sorted(set(int(f) for f in g)))
    print(f"blocked CV：{len(folds)} 折（每折含连续帧块，隔离带 5 帧）")

    all_res = []
    for seed in range(a.seeds):
        oof = np.full(len(rows), np.nan)
        for fi, (tr_f, te_f) in enumerate(folds, 1):
            tr = np.array([i for i, f in enumerate(g) if f in tr_f])
            te = np.array([i for i, f in enumerate(g) if f in te_f])
            if not len(tr) or not len(te):
                continue
            torch.manual_seed(fi * 100 + seed)
            net = SetNet(X.shape[-1])
            opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
            lossf = nn.MSELoss()
            # 3.2.3：稳健化必须在「折内训练部分」上拟合，防止泄漏
            if a.robust:
                from y132_robust import RobustFit
                Xf = RobustFit().fit(X[tr], M[tr]).transform(X, M)
            else:
                Xf = X
            mu = Xf[tr].reshape(-1, X.shape[-1]).mean(0)
            sd = Xf[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
            Xn = (Xf - mu) / sd
            emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
            En = (E - emu) / esd
            xt, mt, et, yt = map(torch.from_numpy, (Xn[tr], M[tr], En[tr], Y[tr]))
            xv, mv, ev = map(torch.from_numpy, (Xn[te], M[te], En[te]))
            n = len(tr)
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
                oof[te] = net(xv, mv, ev).numpy()
        if not np.isfinite(oof).all():
            raise RuntimeError("折外预测不完整")
        m = metrics(rows, oof)
        all_res.append(m)
        print(f"  seed {seed}: 帧内 {m['GA_frame_spearman_median']} | MAE {m['GB_mae']} "
              f"| 跨帧 {m['GC_cross_frame_spearman']} | 最差k段 {m['GD_worst_k']}", flush=True)

    def agg(key):
        v = [r[key] for r in all_res]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}

    by_k_all = {}
    for kk in all_res[0]["GD_mae_by_k"]:
        v = [r["GD_mae_by_k"][kk] for r in all_res if kk in r["GD_mae_by_k"]]
        if v:
            by_k_all[kk] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}

    res = {
        "n_rows": len(rows), "n_frames": len({r["frame"] for r in rows}),
        "block_dim": int(X.shape[-1]), "hidden": H, "epochs": EPOCHS, "seeds": a.seeds,
        "split": "连续帧五折，五帧隔离带，折外预测",
        "per_seed": all_res,
        "summary": {
            "GA_frame_spearman": agg("GA_frame_spearman_median"),
            "GB_mae": agg("GB_mae"),
            "GC_cross_frame_spearman": agg("GC_cross_frame_spearman"),
            "GD_worst_k": agg("GD_worst_k"),
            "GD_mae_by_k": by_k_all,
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

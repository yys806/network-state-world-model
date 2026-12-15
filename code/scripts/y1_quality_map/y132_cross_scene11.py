#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.1.9 / Y1.5.1：11 维质量映射的跨场景重测（一次不重训）。

预注册：record/3.1.9-Y151--跨场景重测-11维.md（判据跑前锁死）

流程：
  1. 场景 A（140–239，3,867 条）11 维全量训练 → 存 ckpt
  2. 直接预测场景 B（12 帧，1,437 条），不重训、不调参
  3. 判 X-A / X-B / X-C

判据：
  K1  场景 B 帧数=322；12 帧全命中；条数相等；无 NaN
  X-A 帧内相关中位 ≥0.60
  X-B MAE ≤0.08 且显著优于场景 B 自己的常数均值（配对 bootstrap 下界>0）
  X-C 跨帧相关 ≥0.50

用法：
  python y132_cross_scene11.py --feat-b <场景B特征.json> [--out ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

if __package__:
    from .run_paths import RESULTS, checked_output, run_directory
else:
    from run_paths import RESULTS, checked_output, run_directory

FEAT_A = RESULTS / "s9v4/y132_block_features.json"
LAB_B = RESULTS / "s9v4/s8_labels.json"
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


def blocks(row, feats, use_pc=True, energy_fn=None, mode="off"):
    """11 维（off）/ 11 维替换分位（replace）/ 15 维绝对+相对（aug）。"""
    fk = str(row["frame"])
    out = []
    for s in row["slots"]:
        if not (0 <= s[2] < 5 and 0 <= s[3] < 15):
            raise ValueError(f"空间坐标越界：{s}")
        i = SRC_IDX[str(s[0])]
        oh = [0.0, 0.0, 0.0]
        oh[i] = 1.0
        e_raw = float(s[4])
        e_pct = None
        if energy_fn is not None:
            fn = energy_fn.get(int(row["frame"]))
            if fn is not None:
                e_pct = fn(e_raw)
        e_val = e_pct if (mode == "replace" and e_pct is not None) else e_raw
        base = oh + [e_val, float(s[5]), float(s[2]), float(s[3])]
        if use_pc:
            bid = int(s[2]) * 15 + int(s[3])
            if fk not in feats:
                raise KeyError(f"帧 {fk} 不在特征表里（特征表有 {len(feats)} 帧）")
            base += [float(x) for x in feats[fk][SRC_TAG[i]][bid]]
        if mode == "aug" and e_pct is not None:
            base.append(e_pct)
        out.append(base)
    return np.array(out, float)


def load_a(results=RESULTS):
    context = json.loads((results / "s9v3/frame_ctx.json").read_text(encoding="utf-8"))["rows"]
    rows = []
    for src in ("s9v2/m200v3_5layer.json", "s9v4/s1b_labels.json"):
        d = json.loads((results / src).read_text(encoding="utf-8"))
        for r in d["rows"]:
            if not r.get("slots"):
                continue
            f = int(r["frame"])
            if str(f) not in context:
                continue
            r["frame"] = f
            r["soft_f1"] = float(r["soft_f1"])
            if "budget" not in r:
                r["budget"] = BUDGET[str(r["layer"])]
            rows.append(r)
    return rows


def load_b(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for r in d["rows"]:
        r["frame"] = int(r["frame"])
        r["soft_f1"] = float(r["soft_f1"])
        if "budget" not in r:
            r["budget"] = BUDGET[str(r["layer"])]
        rows.append(r)
    return rows


def pad(rows, feats, n_max, use_pc=True, energy_fn=None, mode="off"):
    if mode == "aug":
        dim = 15
    else:
        dim = DIM if use_pc else 7
    X = np.zeros((len(rows), n_max, dim), np.float32)
    M = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r, feats, use_pc, energy_fn, mode)
        if len(b) > n_max:
            raise ValueError(f"块数 {len(b)} 超过 n_max {n_max}")
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n_max]
        Y[i] = r["soft_f1"]
    return X, M, E, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-b", required=True, help="场景 B 的块级点云特征 json")
    ap.add_argument("--out", default=None, help="默认按维数命名 cross_scene{7,11}.json")
    ap.add_argument("--ckpt", default=None, help="默认按维数命名 u_final{7,11}.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pc", action="store_true", help="对照：7 维（不含点云特征）")
    ap.add_argument("--norm", action="store_true", help="3.2.0：块特征帧内分位替换")
    ap.add_argument("--aug", action="store_true", help="3.2.1：绝对值+帧内分位双给（15 维）")
    ap.add_argument("--robust", action="store_true", help="3.2.3：训练期输入稳健化（log+中位/IQR+裁分位）")
    a = ap.parse_args()
    torch.set_num_threads(2)

    use_pc = not a.no_pc
    if a.aug:
        DIM_USE = 15
    else:
        DIM_USE = DIM if use_pc else 7
    # 默认产物名按「维数 + 变体」分开，防止对照覆盖同名权重（见 error/跨场景对照覆盖模型权重-error.md）
    tag = str(DIM_USE) + ("_norm" if a.norm else "") + ("_aug" if a.aug else "") + ("_robust" if a.robust else "")
    output = checked_output(a.out) if a.out else None
    checkpoint = checked_output(a.ckpt) if a.ckpt else None
    if output is None or checkpoint is None:
        directory = run_directory(f"cross-scene-{tag}")
        output = output or directory / f"cross_scene{tag}.json"
        checkpoint = checkpoint or directory / f"u_final{tag}.pt"
    if output == checkpoint:
        ap.error("--out and --ckpt must point to different files")
    a.out, a.ckpt = output, checkpoint
    feat_a = json.load(open(str(FEAT_A), encoding="utf-8"))
    feat_b = json.load(open(a.feat_b, encoding="utf-8"))

    rows_a = load_a()
    rows_b = load_b(LAB_B)
    print(f"场景 A：{len(rows_a)} 条 / {len({r['frame'] for r in rows_a})} 帧")
    print(f"场景 B：{len(rows_b)} 条 / {len({r['frame'] for r in rows_b})} 帧")
    print(f"场景 B 特征表：{len(feat_b)} 帧")

    # ---- K1 链路检查 ----
    fb_frames = {r["frame"] for r in rows_b}
    miss = sorted(f for f in fb_frames if str(f) not in feat_b)
    if miss:
        raise SystemExit(f"[K1 失败] 场景 B 这些帧没有特征：{miss}")
    n_nonempty_b = sum(1 for f in feat_b.values() for s in f.values() for blk in s if blk[0] > 0)
    print(f"[K1] 场景 B 特征非空块 {n_nonempty_b} 个")

    # ---- 训练（场景 A 全量，不交叉验证）----
    efn_a = efn_b = None
    mode = "off"
    if a.aug:
        from y132_norm import build_pc_aug, build_energy_norm, check_range_aug
        feat_a = build_pc_aug(feat_a)
        feat_b = build_pc_aug(feat_b)
        efn_a = build_energy_norm(rows_a)
        efn_b = build_energy_norm(rows_b)
        bad_a, bad_b = check_range_aug(feat_a), check_range_aug(feat_b)
        if bad_a or bad_b:
            raise SystemExit(f"[K2 失败] 分位列超出 [0,1]：A {bad_a} 处、B {bad_b} 处")
        mode = "aug"
        print(f"[双给] 绝对值保留 + 追加帧内分位 → 15 维（A {len(feat_a)} 帧、B {len(feat_b)} 帧）；K2 通过")
    elif a.norm:
        from y132_norm import build_pc_norm, build_energy_norm, check_range
        feat_a = build_pc_norm(feat_a)
        feat_b = build_pc_norm(feat_b)
        efn_a = build_energy_norm(rows_a)
        efn_b = build_energy_norm(rows_b)
        bad_a, bad_b = check_range(feat_a), check_range(feat_b)
        if bad_a or bad_b:
            raise SystemExit(f"[K2 失败] 归一化后超出 [0,1]：A {bad_a} 处、B {bad_b} 处")
        print(f"[归一化] 点数/高度跨度/高于地面占比 → 帧内分位（A {len(feat_a)} 帧、B {len(feat_b)} 帧）；"
              f"能量 → 帧内分位（A {len(efn_a)} 帧、B {len(efn_b)} 帧）；K2 范围检查通过")
        mode = "replace"

    n_max = max(len(r["slots"]) for r in rows_a)
    Xa, Ma, Ea, Ya = pad(rows_a, feat_a, n_max, use_pc, efn_a, mode)
    rf = None
    if a.robust:
        from y132_robust import RobustFit
        rf = RobustFit().fit(Xa, Ma)
        Xa = rf.transform(Xa, Ma)
        print(f"[稳健化] 统计量只在训练集拟合；能量/点数/高度跨度/密度 取 log1p + 中位/IQR + 裁 p0.5–p99.5，高于地面占比只做后两步")
    mu = Xa.reshape(-1, DIM_USE).mean(0)
    sd = Xa.reshape(-1, DIM_USE).std(0) + 1e-6
    emu, esd = Ea.mean(0), Ea.std(0) + 1e-6
    Xn = (Xa - mu) / sd
    En = (Ea - emu) / esd

    torch.manual_seed(a.seed)
    net = SetNet(DIM_USE)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    lossf = nn.MSELoss()
    xt, mt, et, yt = map(torch.from_numpy, (Xn, Ma, En, Ya))
    n = len(rows_a)
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
            opt.step()
    net.eval()
    # 样本内 MAE 仅作健全性检查，不作为判据
    with torch.no_grad():
        tr_mae = float(np.abs(net(xt, mt, et).numpy() - Ya).mean())
    print(f"[健全性] 场景 A 样本内 MAE {tr_mae:.4f}（不作判据）")

    Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "hidden": H, "mu": mu, "sd": sd,
                "emu": emu, "esd": esd, "n_max": n_max, "dim": DIM_USE}, a.ckpt)

    # ---- 预测场景 B（不重训）----
    Xb, Mb, Eb, Yb = pad(rows_b, feat_b, n_max, use_pc, efn_b, mode)
    if a.robust:
        Xb = rf.transform(Xb, Mb)
    Xbn = (Xb - mu) / sd
    Ebn = (Eb - emu) / esd
    with torch.no_grad():
        pred = net(torch.from_numpy(Xbn), torch.from_numpy(Mb), torch.from_numpy(Ebn)).numpy()
    if not np.isfinite(pred).all():
        raise SystemExit("[K1 失败] 预测含 NaN/Inf")
    if len(pred) != len(rows_b):
        raise SystemExit(f"[K1 失败] 条数不等 {len(pred)} vs {len(rows_b)}")

    y = Yb.astype(float)
    fr = np.array([r["frame"] for r in rows_b])
    from scipy.stats import spearmanr
    within = []
    for f in np.unique(fr):
        m = fr == f
        if np.ptp(pred[m]) == 0 or np.ptp(y[m]) == 0:
            continue
        within.append(float(spearmanr(pred[m], y[m]).statistic))
    cross = float(spearmanr(pred, y).statistic) if len(within) > 1 else float("nan")
    mae = float(np.abs(pred - y).mean())
    base = float(np.abs(y.mean() - y).mean())

    rng = np.random.default_rng(0)
    diff = np.abs(y.mean() - y) - np.abs(pred - y)   # >0 表示比常数均值好
    byf = {}
    for i, f in enumerate(fr):
        byf.setdefault(int(f), []).append(i)
    frames = sorted(byf)
    bs = []
    for _ in range(3000):
        pick = rng.integers(0, len(frames), len(frames))
        idx = [i for p in pick for i in byf[frames[p]]]
        bs.append(float(diff[idx].mean()))
    lo, hi = np.percentile(bs, [2.5, 97.5])

    X_A = float(np.median(within))
    # ---- 诊断：水平校准上限（oracle，仅用于判断「该不该做校准层」）----
    p1 = pred - (pred.mean() - y.mean())
    mae_global = float(np.abs(p1 - y).mean())
    p2 = pred.copy()
    for f in np.unique(fr):
        m = fr == f
        p2[m] = pred[m] - (pred[m].mean() - y[m].mean())
    mae_frame = float(np.abs(p2 - y).mean())
    # 线性重标定上限（oracle）：pred' = a*pred + b，最小二乘拟合
    A = np.vstack([pred, np.ones_like(pred)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    p3 = A @ coef
    mae_linear = float(np.abs(p3 - y).mean())
    # 单调分位映射上限（oracle）：把 pred 的经验分布映射到 y 的经验分布
    order = np.argsort(pred)
    p4 = np.empty_like(pred)
    p4[order] = np.sort(y)
    mae_quantile = float(np.abs(p4 - y).mean())
    # ---- 诊断：零质量样本与误差方向 ----
    zero = y <= 1e-9
    pos = ~zero
    diag_zero = {
        "零真值占比": round(float(zero.mean()), 4),
        "零真值块上预测均值": round(float(pred[zero].mean()), 4) if zero.any() else None,
        "零真值块上MAE": round(float(np.abs(pred[zero] - y[zero]).mean()), 4) if zero.any() else None,
        "正真值块上MAE": round(float(np.abs(pred[pos] - y[pos]).mean()), 4) if pos.any() else None,
        "有符号平均误差": round(float((pred - y).mean()), 4),
    }
    X_A = float(np.median(within))
    res = {
        "task": "3.1.9 / Y1.5.1", "block_dim": DIM_USE, "seed": a.seed,
        "train_scene": "A 2025_05_06_08_16_50 (140-239, 3867 条)",
        "test_scene": "B 2025_05_05_23_26_24 (12 帧, 1437 条)",
        "n_rows_b": len(rows_b), "n_frames_b": len(frames),
        "feat_frames_b": len(feat_b),
        "truth_mean_B": round(float(y.mean()), 4),
        "pred_mean_B": round(float(pred.mean()), 4),
        "train_insample_mae": round(tr_mae, 4),
        "X_A_frame_spearman_median": round(X_A, 4),
        "X_B_mae": round(mae, 4),
        "X_B_const_mean_mae": round(base, 4),
        "X_B_paired_diff_mean": round(float(diff.mean()), 4),
        "X_B_paired_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "X_C_cross_frame_spearman": round(float(cross), 4),
        "diag_MAE_减整场景偏移_oracle": round(mae_global, 4),
        "diag_MAE_减每帧偏移_oracle": round(mae_frame, 4),
        "diag_MAE_线性重标定_oracle": round(mae_linear, 4),
        "diag_MAE_分位映射_oracle": round(mae_quantile, 4),
        "diag_pred_std": round(float(pred.std()), 4),
        "diag_truth_std": round(float(y.std()), 4),
        "diag_zero": diag_zero,
        "passed": {
            "X_A": X_A >= 0.60,
            "X_B": mae <= 0.08 and float(lo) > 0,
            "X_C": float(cross) >= 0.50,
        },
    }
    res["verdict"] = ("可跨场景使用" if all(res["passed"].values())
                      else ("排序可迁移、绝对标尺不可迁移" if res["passed"]["X_A"] and res["passed"]["X_C"]
                            else "仅同场景有效"))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-D 独立帧级偏差支路（预注册 3.0.8）。

结构：
    U(块集) = U_block(块级 + 帧级2维) + b(帧级7维)
    b: Linear(7 -> 1)，9 个参数，wd=0.1（比主模型强 1000 倍）

训练（两步，见预注册 2.4）：
    1. 训主模型（与基线完全一致：batch=64、220 epoch、lr=3e-3、wd=1e-4）
    2. 冻结主模型，只训 b：loss = MSE(U_block.detach() + b(z), y)

⚠️ 关键：第 1 步与基线逐字一致，所以 D 组的 U_block 应该与 A 组预测**逐位相同**。
   若不同，就是实现走样（预注册 L4 的检查）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 2026-12-13 迁入项目仓后改根路径：
#   数据文件（results/ 下的 json）仍在工作区，脚本本体已在本目录
#   ROOT_DATA 指向工作区数据；脚本之间的 import 用本文件所在目录
P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/y132_bias.json"

SEEDS = (0, 1, 2)
EPOCHS = 220
BATCH = 64          # 🔴 不许改
LR = 3e-3
WD_MAIN = 1e-4
WD_BIAS = float(os.environ.get("Y132_WD_BIAS", "0.1"))   # 偏差支路强正则；子进程靠环境变量传入
LR_BIAS = 1e-2
EPOCHS_BIAS = 300


def build_setnet_class():
    import torch.nn as nn

    class _SetNet(nn.Module):
        def __init__(self, block_dim=7, frame_dim=2, H=64):
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(block_dim, H), nn.ReLU(),
                                     nn.Linear(H, H), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(3 * H + frame_dim, H), nn.ReLU(),
                                      nn.Linear(H, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x, mask, extra):
            import torch
            h = self.phi(x) * mask.unsqueeze(-1)
            cnt = mask.sum(1, keepdim=True).clamp(min=1)
            pooled = torch.cat([h.sum(1), h.sum(1) / cnt,
                                h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values],
                               dim=1)
            return self.head(torch.cat([pooled, extra], dim=1)).squeeze(-1)

    return _SetNet


def load_ctx():
    """帧级 7 维：2 个原有（预算、块数占比）+ 5 个候选量。来源必须是 greedy200。"""
    from y132_features import CAND_KEYS
    path = P / "results/s9v3/frame_ctx_greedy200.json"
    if not path.exists():
        raise FileNotFoundError(f"缺 {path}——不许退回旧表")
    d = json.load(open(path, encoding="utf-8"))
    rows = d.get("rows", d)
    out = {}
    for k, v in rows.items():
        try:
            fr = int(k)
        except (TypeError, ValueError):
            continue
        if all(c in v for c in CAND_KEYS):
            out[fr] = [float(v[c]) for c in CAND_KEYS]
    print(f"  帧级候选量：{path.name}，{len(out)} 帧 ({min(out)}–{max(out)})")
    return out


def build_arrays():
    from y1_setnet import load
    from y132_features import CAND_KEYS
    rows = load()
    ctx = load_ctx()
    fr = np.array([r["frame"] for r in rows], np.int32)
    ks = np.array([len(r["slots"]) for r in rows], np.int32)
    kmax = int(ks.max())
    SRC = {"V": 0, "R": 1, "D": 2}

    X = np.zeros((len(rows), kmax, 7), np.float32)
    M = np.zeros((len(rows), kmax), np.float32)
    Y = np.zeros(len(rows), np.float32)
    E = np.zeros((len(rows), 2), np.float32)      # 主模型用的帧级 2 维
    Z = np.zeros((len(rows), 2 + len(CAND_KEYS)), np.float32)  # 偏差支路用的 7 维

    for i, r in enumerate(rows):
        for j, s in enumerate(r["slots"]):
            X[i, j, SRC.get(str(s[0]), 0)] = 1.0
            X[i, j, 3] = float(s[4])
            X[i, j, 4] = float(s[5])
            X[i, j, 5] = float(s[2])
            X[i, j, 6] = float(s[3])
            M[i, j] = 1.0
        Y[i] = float(r["soft_f1"])
        E[i, 0] = float(r.get("budget", 0)) / 120000.0
        E[i, 1] = len(r["slots"]) / float(kmax)
        cand = ctx.get(int(r["frame"]), [0.0] * len(CAND_KEYS))
        Z[i, :2] = E[i]
        Z[i, 2:] = cand
    return X, M, E, Z, Y, fr, ks


def blocked_folds(frames):
    fs = sorted(frames)
    size = int(np.ceil(len(fs) / 5))
    out = []
    for b in range(5):
        blk = set(fs[b * size:(b + 1) * size])
        if not blk:
            continue
        lo, hi = min(blk), max(blk)
        out.append((set(f for f in fs if f < lo - 5 or f > hi + 5), blk))
    return out


def train_one(job):
    """返回 (seed, k, pred_base, pred_bias, bias_weights, pred_bias_smoke_info)。"""
    seed, k, Xtr, Mtr, Etr, Ytr, Xte, Mte, Ete, Ztr, Zte = job
    import torch
    torch.set_num_threads(1)
    SetNet = build_setnet_class()

    # ---- 第 1 步：主模型（与基线逐字一致）----
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    emu = Etr.mean(0)
    esd = Etr.std(0) + 1e-6

    torch.manual_seed(seed * 100 + k)
    net = SetNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD_MAIN)
    lossf = torch.nn.MSELoss()

    Xt = torch.from_numpy(np.ascontiguousarray((Xtr - mu) / sd))
    Mt = torch.from_numpy(np.ascontiguousarray(Mtr))
    Et = torch.from_numpy(np.ascontiguousarray((Etr - emu) / esd))
    Yt = torch.from_numpy(np.ascontiguousarray(Ytr))
    n = len(Ytr)

    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(net(Xt[j], Mt[j], Et[j]), Yt[j]).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        pred_base_tr = net(Xt, Mt, Et)
        pred_base_te = net(torch.from_numpy(np.ascontiguousarray((Xte - mu) / sd)),
                           torch.from_numpy(np.ascontiguousarray(Mte)),
                           torch.from_numpy(np.ascontiguousarray((Ete - emu) / esd))).numpy()

    # ---- 第 2 步：冻结主模型，只训偏差支路 b ----
    zmu = Ztr.mean(0)
    zsd = Ztr.std(0) + 1e-6
    Zt = torch.from_numpy(np.ascontiguousarray((Ztr - zmu) / zsd)).float()
    ZteT = torch.from_numpy(np.ascontiguousarray((Zte - zmu) / zsd)).float()

    b = torch.nn.Linear(Zt.shape[1], 1)
    torch.nn.init.zeros_(b.weight)
    torch.nn.init.zeros_(b.bias)
    optb = torch.optim.Adam(b.parameters(), lr=LR_BIAS, weight_decay=WD_BIAS)

    base_tr = pred_base_tr.detach()
    for _ in range(EPOCHS_BIAS):
        optb.zero_grad()
        out = base_tr + b(Zt).squeeze(-1)
        loss = lossf(out, Yt)
        loss.backward()
        optb.step()

    with torch.no_grad():
        bias_te = b(ZteT).squeeze(-1).numpy()
    w = b.weight.detach().numpy().ravel().tolist()
    bias = b.bias.detach().numpy().ravel().tolist()

    return seed, k, pred_base_te.astype(np.float32), (pred_base_te + bias_te).astype(np.float32), w, bias


def metrics(preds, Y, fr, ks):
    from scipy.stats import spearmanr
    ok = np.isfinite(preds[0])
    preds = [p[ok] for p in preds]
    Y = Y[ok]; fr = fr[ok]; ks = ks[ok]

    maes, within, cross = [], [], []
    for p in preds:
        maes.append(float(np.abs(p - Y).mean()))
        within.append(float(np.median([
            spearmanr(p[fr == f], Y[fr == f]).statistic
            for f in np.unique(fr)
            if np.ptp(p[fr == f]) > 0 and np.ptp(Y[fr == f]) > 0
        ])))
        cross.append(float(spearmanr(p, Y).statistic))

    Pm = np.mean(np.stack(preds, 0), 0)
    bands = {}
    for lo, hi, nm in [(0, 4, "k<=4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 999, "k>=20")]:
        m = (ks >= lo) & (ks <= hi)
        if m.sum() < 20:
            continue
        bands[nm] = {"n": int(m.sum()),
                     "mae": round(float(np.abs(Pm[m] - Y[m]).mean()), 4),
                     "pass_008": bool(np.abs(Pm[m] - Y[m]).mean() <= 0.08)}
    return {"n": int(len(Y)), "frames": int(len(np.unique(fr))),
            "mae": round(float(np.mean(maes)), 4),          # 单种子 MAE 的平均
            "mae_std": round(float(np.std(maes)), 4),
            "mae_per_seed": [round(x, 4) for x in maes],
            "within_spearman": round(float(np.mean(within)), 4),
            "cross_frame_spearman": round(float(np.mean(cross)), 4),
            "bands": bands}


def run(seeds, folds_sel, workers):
    X, M, E, Z, Y, fr, ks = build_arrays()
    folds = blocked_folds(sorted(set(fr.tolist())))
    jobs, meta = [], []
    for seed in seeds:
        for k in folds_sel:
            tr_f, te_f = folds[k]
            tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
            te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                continue
            jobs.append((seed, k, X[tr_idx], M[tr_idx], E[tr_idx], Y[tr_idx],
                         X[te_idx], M[te_idx], E[te_idx], Z[tr_idx], Z[te_idx]))
            meta.append((seed, k, te_idx))

    t0 = time.time()
    with Pool(workers) as pool:
        out = pool.map(train_one, jobs, chunksize=1)
    print(f"  训练完成 {time.time()-t0:.1f}s（{len(jobs)} 个任务，{workers} 进程）")

    nseed = len(seeds)
    pb = {s: np.full(len(Y), np.nan, np.float32) for s in seeds}
    pd_ = {s: np.full(len(Y), np.nan, np.float32) for s in seeds}
    ws = []
    # out 与 meta 一一对应，按顺序回填
    for (seed, k, pbase, pbias, w, b), (_, _, te_idx) in zip(out, meta):
        pb[seed][te_idx] = pbase
        pd_[seed][te_idx] = pbias
        ws.append({"seed": seed, "fold": k, "w": [round(x, 6) for x in w],
                   "b": round(float(b[0]) if isinstance(b, list) else float(b), 6)})
    return ([pb[s] for s in seeds], [pd_[s] for s in seeds], Y, fr, ks, ws, nseed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--smoke", action="store_true", help="冒烟：1 种子 1 折")
    ap.add_argument("--out", default=str(OUT))
    # 2026-12-13 20:00 加：偏差支路正则强度可调（3.1.3 冒烟发现 wd=0.1 把权重压到 1e-3 量级）
    ap.add_argument("--wd-bias", type=float, default=None,
                    help="偏差支路 weight_decay，默认沿用 WD_BIAS=0.1")
    a = ap.parse_args()

    global WD_BIAS
    if a.wd_bias is not None:
        WD_BIAS = a.wd_bias
        # 🔴 必须写环境变量：训练跑在 multiprocessing 子进程里，
        # 子进程重新 import 本模块，改 global 传不过去（2026-12-13 20:04 踩过：
        # wd 从 0.1 改 0.01 结果逐位相同，就是没生效）
        os.environ["Y132_WD_BIAS"] = repr(float(a.wd_bias))
        print("偏差支路正则已覆盖：wd_bias=%.4g（默认 0.1）" % WD_BIAS)

    t0 = time.time()
    if a.smoke:
        print("=" * 70)
        print("冒烟：seed=0, fold=0")
        print("=" * 70)
        base, bias, Y, fr, ks, ws, _ = run((0,), [0], 2)
        rb = metrics(base, Y, fr, ks)
        rd = metrics(bias, Y, fr, ks)
        print(f"\n  基线  : MAE {rb['mae']:.4f}  帧内 {rb['within_spearman']:.4f}")
        print(f"  加偏差: MAE {rd['mae']:.4f}  帧内 {rd['within_spearman']:.4f}")
        print(f"\n  S-1 跑通            : ✅")
        print(f"  S-2 方向对(MAE降)   : {'✅' if rd['mae'] < rb['mae'] else '❌'}  "
              f"Δ {rd['mae']-rb['mae']:+.4f}")
        print(f"  S-3 帧内不掉>0.01   : "
              f"{'✅' if rd['within_spearman'] >= rb['within_spearman']-0.01 else '❌'}  "
              f"Δ {rd['within_spearman']-rb['within_spearman']:+.4f}")
        w0 = ws[0]["w"]
        print(f"  S-4 权重非全零      : {'✅' if any(abs(x) > 1e-6 for x in w0) else '❌'}")
        print(f"  b 权重: {[round(x,4) for x in w0]}  偏置 {ws[0]['b']}")
        res = {"smoke": True, "base": rb, "bias": rd, "weights": ws,
               "S2_pass": bool(rd["mae"] < rb["mae"]),
               "S3_pass": bool(rd["within_spearman"] >= rb["within_spearman"] - 0.01),
               "S4_pass": bool(any(abs(x) > 1e-6 for x in w0)),
               "wall_seconds": round(time.time() - t0, 1)}
    else:
        print("=" * 70)
        print("全量：3 种子 × 5 折")
        print("=" * 70)
        base, bias, Y, fr, ks, ws, _ = run(SEEDS, list(range(5)), a.workers)
        rb = metrics(base, Y, fr, ks)
        rd = metrics(bias, Y, fr, ks)

        print(f"\n{'':<10}{'MAE':>9}{'帧内ρ':>9}{'跨帧ρ':>9}"
              f"{'k≤4':>9}{'5-9':>9}{'10-19':>9}{'k≥20':>9}")
        for nm, r in (("基线", rb), ("加偏差", rd)):
            bands = r["bands"]
            print(f"{nm:<10}{r['mae']:>9.4f}{r['within_spearman']:>9.4f}"
                  f"{r['cross_frame_spearman']:>9.4f}"
                  f"{bands['k<=4']['mae']:>9.4f}{bands['5-9']['mae']:>9.4f}"
                  f"{bands['10-19']['mae']:>9.4f}{bands['k>=20']['mae']:>9.4f}")

        checks = {
            "P1_帧内不退化": rd["within_spearman"] >= 0.7965,
            "P2_跨帧不退化": rd["cross_frame_spearman"] >= 0.6691,
            "P3_MAE改善": rd["mae"] <= 0.0717,
            "P4_10-19过线": rd["bands"]["10-19"]["pass_008"],
            "P5_k>=20过线": rd["bands"]["k>=20"]["pass_008"],
        }
        print()
        for kname, v in checks.items():
            print(f"  {kname:<16}{'✅' if v else '❌'}")
        res = {"smoke": False, "base": rb, "bias": rd, "checks": checks,
               "all_pass": all(checks.values()), "weights": ws,
               "wall_seconds": round(time.time() - t0, 1)}

    res["config"] = {"seeds": list(SEEDS), "epochs": EPOCHS, "batch": BATCH,
                     "lr": LR, "wd_main": WD_MAIN, "wd_bias": WD_BIAS,
                     "lr_bias": LR_BIAS, "epochs_bias": EPOCHS_BIAS,
                     "torch_threads_per_proc": 1}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n总用时 {res['wall_seconds']} 秒 → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.3.2-C 四组对照：接 5 个帧级候选量。

严格按 3.0.5 预注册：
  A  块 7 维 + 帧 2 维            = 原基线（复现 3.0.4 的 0.0717）
  B  块 7 维 + 帧 7 维            ← 预先指定的验收对象
  C  块 12 维 + 帧 2 维
  D  块 12 维 + 帧 7 维

只改输入，不改训练：batch=64、epoch=220、lr=3e-3、wd=1e-4、种子 0/1/2、
blocked CV 5 折 + 5 帧隔离带、15 进程并行每进程 1 线程（见 code/快速训练跑法.md）。

5 个候选量（3.0.4 第八节实测有信息量的）：
  k_ref / bytes_ref / energy_p95 / energy_med / n_src_cand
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

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
CTX200 = P / "results/s9v3/frame_ctx_greedy200.json"     # 200 帧的 greedy 候选量
CTX100 = P / "results/s9v3/frame_ctx.json"               # 兜底：100 帧旧文件
OUT = P / "results/s9v4/y132_ablation.json"

SEEDS = (0, 1, 2)
EPOCHS = 220
BATCH = 64          # 🔴 不许改（改大会训练不足）
LR = 3e-3
WD = 1e-4
CAND_KEYS = ["k_ref", "bytes_ref", "energy_p95", "energy_med", "n_src_cand"]


# ---------------- 数据 ----------------
def load_ctx():
    """读帧级候选量。优先 200 帧新版，退回 100 帧旧版。"""
    for path in (CTX200, CTX100):
        if not path.exists():
            continue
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
        if out:
            print(f"  帧级候选量来源：{path.name}，{len(out)} 帧 "
                  f"({min(out)}–{max(out)})")
            return out
    raise FileNotFoundError("找不到可用的帧级候选量文件")


def build_arrays(block_dim, frame_dim):
    """block_dim: 7 或 12；frame_dim: 2 或 7。"""
    from y1_setnet import load
    rows = load()
    ctx = load_ctx()
    fr = np.array([r["frame"] for r in rows], np.int32)
    ks = np.array([len(r["slots"]) for r in rows], np.int32)
    kmax = int(ks.max())
    SRC = {"V": 0, "R": 1, "D": 2}

    X = np.zeros((len(rows), kmax, block_dim), np.float32)
    M = np.zeros((len(rows), kmax), np.float32)
    Y = np.zeros(len(rows), np.float32)
    E = np.zeros((len(rows), frame_dim), np.float32)

    miss = []
    for i, r in enumerate(rows):
        cand = ctx.get(int(r["frame"]))
        if cand is None:
            miss.append(int(r["frame"]))
            cand = [0.0] * len(CAND_KEYS)
        for j, s in enumerate(r["slots"]):
            X[i, j, SRC.get(str(s[0]), 0)] = 1.0
            X[i, j, 3] = float(s[4])       # 能量
            X[i, j, 4] = float(s[5])       # 字节
            X[i, j, 5] = float(s[2])       # 空间行
            X[i, j, 6] = float(s[3])       # 空间列
            if block_dim > 7:
                # C/D 组：把该帧的 5 个候选量复制到每块（同帧同值）
                X[i, j, 7:12] = cand
            M[i, j] = 1.0
        Y[i] = float(r["soft_f1"])
        E[i, 0] = float(r.get("budget", 0)) / 120000.0
        E[i, 1] = len(r["slots"]) / float(kmax)
        if frame_dim > 2:
            # 只填该帧实际有的维度（允许 frame_dim=3 这种"只加一个候选量"）
            n_cand = frame_dim - 2
            E[i, 2:2 + n_cand] = cand[:n_cand]

    if miss:
        print(f"  ⚠️ {len(set(miss))} 帧缺候选量，已填 0：{sorted(set(miss))[:5]}")
    return X, M, E, Y, fr, ks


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


# ---------------- 网络（支持可变维度，结构与原 SetNet 一致） ----------------
def _build_setnet_class():
    """与原 y1_setnet.SetNet 结构完全一致，只把输入维度参数化。
    原结构：phi(7→64→64) + sum/mean/max 三池化 + head(3*64+2→64→32→1)
    """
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


# ---------------- 训练（与原实现逐字一致，只输入维度可变） ----------------
def train_one(job):
    seed, k, Xtr, Mtr, Etr, Ytr, Xte, Mte, Ete = job
    import torch
    torch.set_num_threads(1)
    SetNet = _build_setnet_class()

    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    emu = Etr.mean(0)
    esd = Etr.std(0) + 1e-6

    torch.manual_seed(seed * 100 + k)
    net = SetNet(block_dim=Xtr.shape[-1], frame_dim=Etr.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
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
        pred = net(torch.from_numpy(np.ascontiguousarray((Xte - mu) / sd)),
                   torch.from_numpy(np.ascontiguousarray(Mte)),
                   torch.from_numpy(np.ascontiguousarray((Ete - emu) / esd))).numpy()
    return seed, k, pred.astype(np.float32)


def run_group(name, block_dim, frame_dim, workers):
    print(f"\n{'='*70}\n{name}：块 {block_dim} 维 + 帧 {frame_dim} 维\n{'='*70}")
    t0 = time.time()
    X, M, E, Y, fr, ks = build_arrays(block_dim, frame_dim)
    print(f"  {len(Y)} 条 / {len(set(fr.tolist()))} 帧，k 最大 {ks.max()}，"
          f"构建 {time.time()-t0:.1f}s")

    folds = blocked_folds(sorted(set(fr.tolist())))
    jobs, meta = [], []
    for seed in SEEDS:
        for k, (tr_f, te_f) in enumerate(folds):
            tr_idx = np.array([i for i, f in enumerate(fr) if f in tr_f], np.int32)
            te_idx = np.array([i for i, f in enumerate(fr) if f in te_f], np.int32)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                continue
            jobs.append((seed, k, X[tr_idx], M[tr_idx], E[tr_idx], Y[tr_idx],
                         X[te_idx], M[te_idx], E[te_idx]))
            meta.append((seed, k, te_idx))

    with Pool(workers) as pool:
        out = pool.map(train_one, jobs, chunksize=1)

    per_seed = {s: np.full(len(Y), np.nan, np.float32) for s in SEEDS}
    for (seed, k, pred), (_, _, te_idx) in zip(out, meta):
        per_seed[seed][te_idx] = pred
    preds = [per_seed[s] for s in SEEDS]

    res = metrics(preds, Y, fr, ks)
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["block_dim"] = block_dim
    res["frame_dim"] = frame_dim
    return res, preds, Y, fr, ks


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
        bw = [spearmanr(Pm[m & (fr == f)], Y[m & (fr == f)]).statistic
              for f in np.unique(fr[m])
              if np.ptp(Pm[m & (fr == f)]) > 0 and np.ptp(Y[m & (fr == f)]) > 0]
        bands[nm] = {"n": int(m.sum()),
                     "mae": round(float(np.abs(Pm[m] - Y[m]).mean()), 4),
                     "within_spearman": round(float(np.median(bw)), 4) if bw else None,
                     "pass_008": bool(np.abs(Pm[m] - Y[m]).mean() <= 0.08)}

    return {"n": int(len(Y)), "frames": int(len(np.unique(fr))),
            "mae": round(float(np.mean(maes)), 4),
            "mae_std": round(float(np.std(maes)), 4),
            "mae_per_seed": [round(x, 4) for x in maes],
            "within_spearman": round(float(np.mean(within)), 4),
            "cross_frame_spearman": round(float(np.mean(cross)), 4),
            "bands": bands}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    groups = [("Y1.3.2-A", 7, 2), ("Y1.3.2-B", 7, 7),
              ("Y1.3.2-C", 12, 2), ("Y1.3.2-D", 12, 7)]
    all_res, all_preds = {}, {}
    t_all = time.time()
    for name, bd, fd in groups:
        r, preds, Y, fr, ks = run_group(name, bd, fd, a.workers)
        all_res[name] = r
        all_preds[name] = preds
        print(f"  → MAE {r['mae']}  帧内 {r['within_spearman']}  跨帧 {r['cross_frame_spearman']}")
        for bn, bv in r["bands"].items():
            print(f"     {bn:>7} n={bv['n']:>5} MAE={bv['mae']:.4f} "
                  f"{'✅' if bv['pass_008'] else '❌'}")

    # 配对差（B vs A，按帧 bootstrap）
    from scipy.stats import spearmanr  # noqa: F401
    print(f"\n{'='*70}\n配对差：B − A（按帧 bootstrap 1000 次）\n{'='*70}")
    fr_all = None
    for name in groups:
        pass
    # 用 A 组的 fr 作基准（各组样本一致）
    _, _, Y, fr, ks = run_group.__globals__ and (None, None, None, None, None)
    # 简化：直接读 A 组缓存
    pair = {}
    if "Y1.3.2-A" in all_preds and "Y1.3.2-B" in all_preds:
        # 重建 fr/Y（与 A 组一致）
        X, M, E, Y2, fr2, ks2 = build_arrays(7, 2)
        ok = np.isfinite(all_preds["Y1.3.2-A"][0])
        pa = np.mean(np.stack([p[ok] for p in all_preds["Y1.3.2-A"]], 0), 0)
        pb = np.mean(np.stack([p[ok] for p in all_preds["Y1.3.2-B"]], 0), 0)
        Yb = Y2[ok]; frb = fr2[ok]
        ea = np.abs(pa - Yb); eb = np.abs(pb - Yb)
        rng = np.random.default_rng(0)
        frames = np.unique(frb)
        idx = {f: np.where(frb == f)[0] for f in frames}
        diffs = []
        for _ in range(1000):
            pick = rng.choice(frames, len(frames), replace=True)
            ii = np.concatenate([idx[f] for f in pick])
            diffs.append(float(ea[ii].mean() - eb[ii].mean()))
        diffs = np.sort(diffs)
        pair["B_minus_A"] = {
            "delta": round(float(ea.mean() - eb.mean()), 4),
            "ci95": [round(float(diffs[25]), 4), round(float(diffs[974]), 4)],
            "note": "正值= B 比 A 误差更小（更好）",
        }
        print(f"  ΔMAE(A−B) = {pair['B_minus_A']['delta']:+.4f} "
              f"CI95 {pair['B_minus_A']['ci95']}")

    res = {"groups": all_res, "pair": pair,
           "config": {"seeds": list(SEEDS), "epochs": EPOCHS, "batch": BATCH,
                      "lr": LR, "wd": WD, "workers": a.workers,
                      "torch_threads_per_proc": 1},
           "total_seconds": round(time.time() - t_all, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n总用时 {res['total_seconds']} 秒 → 写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

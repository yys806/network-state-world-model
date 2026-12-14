#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3.2.5 / Y1.5.1：否决实验——质量映射到底有没有决策价值？

预注册：record/3.2.5-Y151--否决实验.md（判据跑前锁死）

## 为什么做这个
两家敌意审稿（Codex / Gemini）一致指出的残留问题：
  ① 低维摘要能否可靠预测「同一帧内哪个块组合更好」？
  ② 这种质量是否「非加性」——即必须用集合函数，而不能用逐块相加？

Codex 明确要求：**首要指标不是 R²、不是全局 MAE，而是「同帧排序」和「决策后悔 Regret」**。

## 指标定义
- Regret = Q(真实最优集合) − Q(模型选出的集合)，越小越好；0 = 选到最优
- 同帧排序 = 逐帧 Spearman(pred, truth) 的中位
- Top-1 命中率 = 模型选中集合恰好是真实最优的比例

## 对照（全部用同一批 held-out 帧）
1. **集合网（11 维）** —— 我们的方法
2. **加性模型（ridge）** —— 只用「各块特征求和/均值/最大 + k + 预算」的线性回归
   → 如果加性模型明显更差，说明质量确实非加性，集合函数有必要
3. **点数贪心**（选 Σ点数最大的一组）—— 无需训练
4. **能量贪心**（Σ能量最大）
5. **字节贪心**（Σ字节最大）
6. **随机**（同帧内随机选）

## 纪律
- blocked CV（连续帧块 + 5 帧隔离带），与既有权威口径一致
- 不调 alpha、不挑种子、不试多种模型
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import y132_setnet11 as M  # 复用 load/blocks/SetNet 口径
# blocked_folds 在 y132_setnet11 里只是 main() 内的局部 import，模块级拿不到，
# 2026-12-14 15:24 因此崩在 AttributeError。这里直接取权威定义（同一函数，5 折+5 帧隔离带）。
from y1_stratified_audit import blocked_folds  # noqa: E402

P = Path(r"D:/hermes-yan/projects/PIJWM")


def agg_features(B, budget_ratio, n_max):
    """加性模型输入：逐块特征求和、均值、最大值 + 块数 + 预算。"""
    k = B.shape[0]
    return np.concatenate([B.sum(0), B.mean(0), B.max(0),
                           [k, k / n_max, budget_ratio]]).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P / "results/s9v4/kill_experiment.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(2)

    rows = M.load()
    print(f"样本 {len(rows)} 条 / {len({r['frame'] for r in rows})} 帧")

    # 每行的块矩阵（11 维）
    blocks_list = [M.blocks(r) for r in rows]
    y = np.array([r["soft_f1"] for r in rows], float)
    fr = np.array([r["frame"] for r in rows])
    n_max = max(len(b) for b in blocks_list)
    print(f"最大块数 {n_max}")

    # 加性模型输入
    agg = np.array([agg_features(b, r["budget"] / 120000.0, n_max)
                    for b, r in zip(blocks_list, rows)])

    X = np.zeros((len(rows), n_max, M.DIM), np.float32)
    Mk = np.zeros((len(rows), n_max), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    for i, (b, r) in enumerate(zip(blocks_list, rows)):
        X[i, :len(b)] = b
        Mk[i, :len(b)] = 1
        E[i] = [r["budget"] / 120000.0, len(b) / n_max]

    from y1_stratified_audit import blocked_folds
    folds = blocked_folds(sorted({int(f) for f in fr}))
    print(f"blocked CV：{len(folds)} 折")

    # 聚合特征标准化（只用训练折）
    per_method = {k: {"pred": np.full(len(rows), np.nan)} for k in
                  ("集合网11维", "加性ridge", "点数贪心", "能量贪心", "字节贪心", "随机")}

    for fi, (tr_f, te_f) in enumerate(folds, 1):
        tr = np.array([i for i, f in enumerate(fr) if f in tr_f])
        te = np.array([i for i, f in enumerate(fr) if f in te_f])
        if not len(tr) or not len(te):
            continue
        print(f"  fold {fi}: 训练 {len(tr)} / 测试 {len(te)}", flush=True)

        # ---- 1. 集合网 ----
        mu = X[tr].reshape(-1, M.DIM).mean(0)
        sd = X[tr].reshape(-1, M.DIM).std(0) + 1e-6
        emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
        Xn = (X - mu) / sd
        En = (E - emu) / esd
        torch.manual_seed(fi * 100 + a.seed)
        net = M.SetNet(M.DIM)
        opt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=1e-4)
        lossf = nn.MSELoss()
        xt, mt, et, yt = map(torch.from_numpy, (Xn[tr], Mk[tr], En[tr], y[tr].astype(np.float32)))
        n = len(tr)
        for _ in range(M.EPOCHS):
            net.train()
            perm = torch.randperm(n)
            for i in range(0, n, M.BATCH):
                idx = perm[i:i + M.BATCH]
                opt.zero_grad()
                lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            per_method["集合网11维"]["pred"][te] = net(
                torch.from_numpy(Xn[te]), torch.from_numpy(Mk[te]), torch.from_numpy(En[te])
            ).numpy()

        # ---- 2. 加性 ridge（闭式解，alpha 固定 1.0，不调）----
        am, asd = agg[tr].mean(0), agg[tr].std(0) + 1e-9
        Atr = (agg[tr] - am) / asd
        Ate = (agg[te] - am) / asd
        ybar = y[tr].mean()
        lam = 1.0
        w = np.linalg.solve(Atr.T @ Atr + lam * np.eye(Atr.shape[1]), Atr.T @ (y[tr] - ybar))
        per_method["加性ridge"]["pred"][te] = Ate @ w + ybar

        # ---- 3-5. 贪心基线（无需训练，直接按特征求和排序）----
        for name, col in (("点数贪心", 7), ("能量贪心", 3), ("字节贪心", 4)):
            for i in te:
                per_method[name]["pred"][i] = blocks_list[i][:, col].sum() if len(blocks_list[i]) else 0.0

        # ---- 6. 随机 ----
        rng = np.random.default_rng(fi * 1000 + a.seed)
        per_method["随机"]["pred"][te] = rng.random(len(te))

    # ---------- 逐帧评估 ----------
    frames = sorted({int(f) for f in fr})
    idx_by_f = {f: np.where(fr == f)[0] for f in frames}

    def frame_regret_list(pred):
        reg_list = []
        for f in frames:
            ii = idx_by_f[f]
            if len(ii) < 2:
                continue
            p, t = pred[ii], y[ii]
            if not np.isfinite(p).all():
                continue
            star = ii[int(np.argmax(t))]
            pick = ii[int(np.argmax(p))]
            reg_list.append(float(y[star] - y[pick]))
        return np.array(reg_list)

    def frame_metrics(pred):
        reg, hit, rho = [], [], []
        for f in frames:
            ii = idx_by_f[f]
            if len(ii) < 2:
                continue
            p, t = pred[ii], y[ii]
            if not np.isfinite(p).all():
                continue
            star = ii[int(np.argmax(t))]
            pick = ii[int(np.argmax(p))]
            reg.append(float(y[star] - y[pick]))
            hit.append(1.0 if pick == star else 0.0)
            if np.ptp(p) > 0 and np.ptp(t) > 0:
                rho.append(float(spearmanr(p, t).statistic))
        return {
            "n_frames": len(reg),
            "regret_mean": round(float(np.mean(reg)), 4),
            "regret_median": round(float(np.median(reg)), 4),
            "regret_p90": round(float(np.percentile(reg, 90)), 4),
            "top1_hit": round(float(np.mean(hit)), 4),
            "frame_spearman_median": round(float(np.median(rho)), 4) if rho else None,
        }

    out = {"task": "3.2.5 / Y1.5.1", "n_rows": len(rows), "n_frames": len(frames),
           "folds": len(folds), "seed": a.seed,
           "oracle_note": "Regret = Q(真实最优) − Q(选中)；0 表示选到最优",
           "results": {}}
    for name, d in per_method.items():
        out["results"][name] = frame_metrics(d["pred"])
        per_method[name]["regret_per_frame"] = frame_regret_list(d["pred"])
        r = out["results"][name]
        print(f"{name:<12} regret均值 {r['regret_mean']:.4f} | 中位 {r['regret_median']:.4f} "
              f"| P90 {r['regret_p90']:.4f} | Top1 {r['top1_hit']:.3f} | 同帧ρ {r['frame_spearman_median']}")

    # ---------- 配对 bootstrap（逐帧配对，3000 次）----------
    base = per_method["集合网11维"]["regret_per_frame"]

    def paired_ci(other, n_boot=3000, seed=0):
        rng = np.random.default_rng(seed)
        diff = per_method[other]["regret_per_frame"] - base   # >0 表示对方更差 = 我们更好
        n = len(diff)
        if n == 0:
            return None
        bs = [float(diff[rng.integers(0, n, n)].mean()) for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"diff_mean": round(float(diff.mean()), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)]}

    out["paired_vs_集合网"] = {k: paired_ci(k) for k in
                             ("加性ridge", "点数贪心", "能量贪心", "字节贪心", "随机")}

    # 集合网 vs 加性：直接比 regret
    setr = out["results"]["集合网11维"]["regret_mean"]
    add = out["results"]["加性ridge"]["regret_mean"]
    out["verdict"] = {
        "集合网优于加性ridge": bool(setr < add),
        "regret差(加性−集合)": round(add - setr, 4),
        "集合网优于点数贪心": bool(setr < out["results"]["点数贪心"]["regret_mean"]),
        "集合网优于随机": bool(setr < out["results"]["随机"]["regret_mean"]),
    }
    print("\n判决：", json.dumps(out["verdict"], ensure_ascii=False))

    # 诊断：按折拆 regret（检查折间是否一致；100 帧来自两个标签源，折 1 训练/测试跨源）
    frame_fold = {}
    for fi, (_, te_f) in enumerate(folds, 1):
        for f in te_f:
            frame_fold[int(f)] = fi
    out["by_fold"] = {}
    for name, d in per_method.items():
        pred = d["pred"]
        per = {}
        for fi in range(1, len(folds) + 1):
            reg = []
            for f in frames:
                if frame_fold.get(f) != fi:
                    continue
                ii = idx_by_f[f]
                if len(ii) < 2:
                    continue
                p, t = pred[ii], y[ii]
                if not np.isfinite(p).all():
                    continue
                reg.append(float(t.max() - t[int(np.argmax(p))]))
            per[str(fi)] = {"n_frames": len(reg),
                            "regret_mean": round(float(np.mean(reg)), 4) if reg else None}
        out["by_fold"][name] = per
    print("按折 regret 均值：")
    for name in out["by_fold"]:
        print(f"  {name:<10}", {k: v["regret_mean"] for k, v in out["by_fold"][name].items()})

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # 存逐行预测：以后做任何配对比较/诊断都不必重训（训练 5 折约 8 分钟）
    out["pred"] = {name: [None if not np.isfinite(v) else round(float(v), 6)
                          for v in d["pred"]] for name, d in per_method.items()}
    out["row_frame"] = [int(f) for f in fr]
    out["row_y"] = [round(float(v), 6) for v in y]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n已写 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零成本核实：C51 的 slot 索引判定是否写反。

只回答一个问题：把 blocks_v1 的 (s[1], s[3]) 换成 (s[2], s[3])，
同帧同族内相关 R1 是变好还是变差。

不训练新东西、不改任何既有结果文件；只在本机 CPU 2 线程跑。
输出：results/s9v4/c51_recheck.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import load            # noqa: E402
from y1_stratified_audit import blocked_folds   # noqa: E402
from y1_y111_four import SetNetD  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/c51_recheck.json"
SEEDS = (0, 1, 2)


def blocks(row, row_idx, col_idx):
    """row_idx/col_idx 指定从 slot 的哪两位取空间坐标。"""
    out = []
    for s in row["slots"]:
        oh = [0.0, 0.0, 0.0]
        oh[{"V": 0, "R": 1, "D": 2}[str(s[0])]] = 1.0
        out.append(oh + [float(s[4]), float(s[5]), float(s[row_idx]), float(s[col_idx])])
    return np.array(out, np.float32)


def r1_of(rows, fr, fam, X, M, E, Y, folds, seed):
    from scipy.stats import spearmanr
    oof = np.full(len(Y), np.nan)
    for k, (tr_f, te_f) in enumerate(folds):
        tr = np.array([f in tr_f for f in fr])
        te = np.array([f in te_f for f in fr])
        if tr.sum() == 0 or te.sum() == 0:
            continue
        mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
        sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
        emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
        torch.manual_seed(seed * 100 + k)
        net = SetNetD(X.shape[-1])
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        lossf = torch.nn.MSELoss()
        xt = torch.from_numpy((X[tr] - mu) / sd)
        mt = torch.from_numpy(M[tr])
        et = torch.from_numpy((E[tr] - emu) / esd)
        yt = torch.from_numpy(Y[tr])
        n = int(tr.sum())
        for _ in range(220):
            net.train()
            perm = torch.randperm(n)
            for i in range(0, n, 64):
                j = perm[i:i + 64]
                opt.zero_grad()
                lossf(net(xt[j], mt[j], et[j]), yt[j]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            oof[te] = net(torch.from_numpy((X[te] - mu) / sd),
                          torch.from_numpy(M[te]),
                          torch.from_numpy((E[te] - emu) / esd)).numpy().ravel()
    ok = np.isfinite(oof)
    # R1：同帧同族内相关（每帧每族 ≥5 条才算）
    vals = []
    for f in np.unique(fr):
        for g in np.unique(fam):
            m = ok & (fr == f) & (fam == g)
            if m.sum() >= 5 and np.ptp(oof[m]) > 0 and np.ptp(Y[m]) > 0:
                r = spearmanr(oof[m], Y[m]).statistic
                if np.isfinite(r):
                    vals.append(float(r))
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def build(rows, row_idx, col_idx):
    """按指定两位空间坐标构造张量；与 y1_y111_four.pad 同口径。"""
    n = max(len(r["slots"]) for r in rows)
    X = np.zeros((len(rows), n, 7), np.float32)
    M = np.zeros((len(rows), n), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.array([float(r["soft_f1"]) for r in rows], np.float32)
    for i, r in enumerate(rows):
        b = blocks(r, row_idx, col_idx)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1.0
        E[i] = [float(r["budget"]) / 120000.0, len(b) / n]
    return X, M, E, Y


def main() -> int:
    torch.set_num_threads(2)
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    print(f"样本 {len(rows)} 条 / {len(np.unique(fr))} 帧 / {len(folds)} 折", flush=True)

    s1 = [s[1] for r in rows for s in r["slots"]]
    s2 = [s[2] for r in rows for s in r["slots"]]
    s3 = [s[3] for r in rows for s in r["slots"]]
    sem = {"s1": [min(s1), max(s1), len(set(s1))],
           "s2": [min(s2), max(s2), len(set(s2))],
           "s3": [min(s3), max(s3), len(set(s3))]}
    print(f"字段取值 s1={sem['s1']} s2={sem['s2']} s3={sem['s3']}", flush=True)
    p1 = (min(s2) >= 0 and max(s2) < 5) and (min(s3) >= 0 and max(s3) < 15)
    print(f"P-1 字段语义：s2⊂[0,5) 且 s3⊂[0,15) → {'成立' if p1 else '不成立'}", flush=True)

    res = {"samples": len(rows), "frames": int(len(np.unique(fr))),
           "fields": sem, "P1_ok": bool(p1), "configs": {}}

    for tag, ri, ci in (("s1_s3 现用", 1, 3), ("s2_s3 原始", 2, 3)):
        X, M, E, Y = build(rows, ri, ci)
        per, groups = [], []
        for s in SEEDS:
            v, n = r1_of(rows, fr, fam, X, M, E, Y, folds, s)
            per.append(round(v, 4))
            groups.append(n)
            print(f"{tag} seed={s} R1={v:+.4f} (可判组 {n})", flush=True)
        arr = np.array([x for x in per if np.isfinite(x)])
        res["configs"][tag] = {
            "per_seed": per, "judged_groups": groups,
            "mean": round(float(arr.mean()), 4) if len(arr) else None,
            "std": round(float(arr.std()), 4) if len(arr) else None,
        }
        print(f"  → {tag} 均值 {res['configs'][tag]['mean']} ± {res['configs'][tag]['std']}", flush=True)

    a = res["configs"]["s1_s3 现用"]["mean"]
    b = res["configs"]["s2_s3 原始"]["mean"]
    res["P3"] = {
        "delta_mean": round(b - a, 4) if (a is not None and b is not None) else None,
        "verdict": ("索引是主因，Y1.11 裁决作废" if (b is not None and b >= 0.30)
                    else "索引不是主因"),
    }
    print(f"P-3 判定：{res['P3']['verdict']}（Δ={res['P3']['delta_mean']}）", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

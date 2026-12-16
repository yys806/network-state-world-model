#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.11 四配置对照：基线 / A 族内排序损失 / B 11维块特征 / A+B（0 元）。

主判据 R1 = **同帧同族内相关 ≥0.30**（现在 −0.0585）。
评测一律 blocked CV + 5 帧隔离带 + 3 种子；只算准确度（C49）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import SetNet, load  # noqa: E402
from y1_stratified_audit import blocked_folds  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_y111_four_configs.json"
SEEDS = (0, 1, 2)
LAMBDA_RANK = 1.0
SRC_IDX = {"V": 0, "R": 1, "D": 2}


# ---------- 特征 ----------
def _chk(s):
    """slot 语义断言：s[2] 必须是空间行(0..4)、s[3] 空间列(0..14)。
    见 2.8.9 / C52：取 s[1] 会把源行号当空间行。"""
    if not (0 <= s[2] < 5 and 0 <= s[3] < 15):
        raise ValueError(f"空间坐标越界，slot 语义可疑：{s}")


def blocks_v1(row):
    """基线 7 维：源 one-hot(3) + 能量 + 字节 + 空间行 + 空间列。"""
    out = []
    for s in row["slots"]:
        _chk(s)
        oh = [0.0, 0.0, 0.0]
        oh[SRC_IDX[str(s[0])]] = 1.0
        out.append(oh + [float(s[4]), float(s[5]), float(s[2]), float(s[3])])
    return np.array(out, np.float32)


def blocks_v2(row):
    """B：11 维 = 基线 7 维 + 能量分位 + 字节分位 + 能量前25% + 同格跨源数。"""
    slots = row["slots"]
    energies = np.array([float(s[4]) for s in slots], float)
    byts = np.array([float(s[5]) for s in slots], float)
    # 帧内按源分位
    e_q, b_q = np.zeros(len(slots)), np.zeros(len(slots))
    for lab in ("V", "R", "D"):
        idx = [i for i, s in enumerate(slots) if str(s[0]) == lab]
        if not idx:
            continue
        ev = energies[idx]
        bv = byts[idx]
        emed = max(float(np.median(ev)), 1e-9)
        bmed = max(float(np.median(bv)), 1e-9)
        for i in idx:
            e_q[i] = energies[i] / emed
            b_q[i] = byts[i] / bmed
    top = np.percentile(energies, 75) if len(energies) else 0.0
    cell_src = defaultdict(set)
    for s in slots:
        _chk(s)
        cell_src[(s[2], s[3])].add(str(s[0]))   # 空间行=s[2]、空间列=s[3]
    out = []
    for i, s in enumerate(slots):
        oh = [0.0, 0.0, 0.0]
        oh[SRC_IDX[str(s[0])]] = 1.0
        out.append(oh + [float(s[4]), float(s[5]), float(s[2]), float(s[3]),
                         float(e_q[i]), float(b_q[i]),
                         1.0 if energies[i] >= top else 0.0,
                         float(len(cell_src[(s[2], s[3])]))])
    return np.array(out, np.float32)


def pad(rows, fn):
    n = max(len(r["slots"]) for r in rows)
    d = fn(rows[0]).shape[1]
    X = np.zeros((len(rows), n, d), np.float32)
    M = np.zeros((len(rows), n), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.array([float(r["soft_f1"]) for r in rows], np.float32)
    for i, r in enumerate(rows):
        b = fn(r)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        E[i] = [float(r["budget"]) / 120000.0, len(b) / n]
    return X, M, E, Y


class SetNetD(nn.Module):
    def __init__(self, d_in, hidden=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * hidden + 2, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, m, e):
        h = self.phi(x) * m.unsqueeze(-1)
        s = h.sum(1)
        cnt = m.sum(1, keepdim=True).clamp(min=1)
        mean = s / cnt
        mx = (h + (m.unsqueeze(-1) - 1) * 1e9).max(1).values
        z = torch.cat([s, mean, mx, e], dim=1)
        return self.head(z).squeeze(-1)


# ---------- 训练 ----------
def train_fold(Xtr, Mtr, Etr, Ytr, groups, seed, use_rank):
    torch.manual_seed(seed)
    net = SetNetD(Xtr.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    mse = nn.MSELoss()
    xt = torch.from_numpy(Xtr); mt = torch.from_numpy(Mtr)
    et = torch.from_numpy(Etr); yt = torch.from_numpy(Ytr)
    n = len(Ytr)
    # 按 (帧, 族) 分组，供 pairwise 采样
    if use_rank:
        buckets = defaultdict(list)
        for i, g in enumerate(groups):
            buckets[g].append(i)
        pairs = [b for b in buckets.values() if len(b) >= 2]
    for ep in range(220):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            j = perm[i:i + 64]
            opt.zero_grad()
            p = net(xt[j], mt[j], et[j])
            loss = mse(p, yt[j])
            if use_rank and pairs:
                rl, cnt = 0.0, 0
                for _ in range(4):
                    b = pairs[torch.randint(len(pairs), (1,)).item()]
                    if len(b) < 2:
                        continue
                    a1 = b[torch.randint(len(b), (1,)).item()]
                    a2 = b[torch.randint(len(b), (1,)).item()]
                    if a1 == a2:
                        continue
                    dy = float(Ytr[a1] - Ytr[a2])
                    if abs(dy) < 0.01:
                        continue
                    pa = net(xt[a1:a1 + 1], mt[a1:a1 + 1], et[a1:a1 + 1])
                    pb = net(xt[a2:a2 + 1], mt[a2:a2 + 1], et[a2:a2 + 1])
                    rl = rl + torch.nn.functional.softplus(-(pa - pb) * np.sign(dy))
                    cnt += 1
                if cnt:
                    loss = loss + LAMBDA_RANK * (rl / cnt)
            loss.backward()
            opt.step()
    net.eval()
    return net


def evaluate(rows, preds, Y):
    from scipy.stats import spearmanr
    fr = np.array([r["frame"] for r in rows])
    fam = np.array([str(r.get("sampler", r.get("kind", "?"))) for r in rows])
    ok = np.isfinite(preds[0])
    p0 = preds[0][ok]; y = Y[ok]; f = fr[ok]; fm = fam[ok]

    def med(vals):
        return round(float(np.median(vals)), 4) if vals else None

    # R2 同帧内
    w = []
    for x in np.unique(f):
        sel = f == x
        if sel.sum() >= 5 and np.ptp(p0[sel]) > 0 and np.ptp(y[sel]) > 0:
            w.append(float(spearmanr(p0[sel], y[sel]).statistic))
    r2 = med(w)
    # R1 同帧同族内
    w2 = []
    for x in np.unique(f):
        for g in np.unique(fm[f == x]):
            sel = (f == x) & (fm == g)
            if sel.sum() >= 5 and np.ptp(p0[sel]) > 0 and np.ptp(y[sel]) > 0:
                w2.append(float(spearmanr(p0[sel], y[sel]).statistic))
    r1 = med(w2)
    # R3 MAE
    r3 = round(float(np.mean([float(np.abs(p[ok] - Y[ok]).mean()) for p in preds])), 4)
    # R4 有方差族
    r4 = {}
    for g in ("near", "smallk", "perturb_drop"):
        m = fm == g
        if m.sum() < 30:
            r4[g] = None
            continue
        vals = []
        for x in np.unique(f[m]):
            sel = m & (f == x)
            if sel.sum() >= 5 and np.ptp(p0[sel]) > 0 and np.ptp(y[sel]) > 0:
                vals.append(float(spearmanr(p0[sel], y[sel]).statistic))
        r4[g] = med(vals)
    return {"R1_same_frame_same_family": r1, "R2_same_frame": r2, "R3_mae": r3,
            "R4_var_families": r4, "n_groups_R1": len(w2)}


def run_config(name, fn, use_rank):
    rows = load()
    fr = np.array([r["frame"] for r in rows])
    folds = blocked_folds(sorted(set(fr.tolist())))
    X, M, E, Y = pad(rows, fn)
    groups = [f"{r['frame']}|{r.get('sampler', r.get('kind','?'))}" for r in rows]
    preds = []
    for seed in SEEDS:
        oof = np.full(len(Y), np.nan)
        for k, (tr_f, te_f) in enumerate(folds):
            tr = np.array([f in tr_f for f in fr]); te = np.array([f in te_f for f in fr])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
            sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
            emu, esd = E[tr].mean(0), E[tr].std(0) + 1e-6
            net = train_fold((X[tr] - mu) / sd, M[tr], (E[tr] - emu) / esd, Y[tr],
                             [groups[i] for i in np.where(tr)[0]], seed * 100 + k, use_rank)
            with torch.no_grad():
                oof[te] = net(torch.from_numpy((X[te] - mu) / sd),
                              torch.from_numpy(M[te]),
                              torch.from_numpy((E[te] - emu) / esd)).numpy()
        preds.append(oof)
    res = evaluate(rows, preds, Y)
    res["config"] = name
    res["block_dim"] = int(X.shape[2])
    print(name, json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main() -> int:
    torch.set_num_threads(2)
    cfgs = [
        ("基线(7维)", blocks_v1, False),
        ("A(族内排序)", blocks_v1, True),
        ("B(11维)", blocks_v2, False),
        ("A+B", blocks_v2, True),
    ]
    out = []
    for name, fn, rank in cfgs:
        out.append(run_config(name, fn, rank))
    best = max(out, key=lambda r: (r["R1_same_frame_same_family"] or -9))
    verdict = {"best_config": best["config"],
               "R1_pass": (best["R1_same_frame_same_family"] or -9) >= 0.30,
               "note": "R1<0.30 则判族内判断力救不回来，转 C 方案"}
    json.dump({"configs": out, "verdict": verdict}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(verdict, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

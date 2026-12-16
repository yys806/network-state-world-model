# -*- coding: utf-8 -*-
"""2.1.9 集合打分器 U(S)：置换不变（块共享 MLP + mean/max 池化 + 集合头），零 GPU。

输入 results/s9/main_200x28.json（每行一个候选，slots=[src,r,bh,bw,energy,bytes]）。
输出：同帧一致率、相对同层贪心增益、后悔值、可捕获比例；与 GBDT（2.1.8）配对比较。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np
import torch
import torch.nn as nn

PATH = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/main_200x28.json")
OUT = PATH.replace(".json", "_setnet_blockcv.json")
SRC = {"V": 0, "R": 1, "D": 2}
LAYERS = ("20k", "60k", "120k", "inf")
NB = 256.0  # 归一化用（实际格数按帧算会更好，这里用常数足够）


def build(rows, frames):
    """每行 → (块特征 [k,8], 集合特征 [6])，按帧内归一化能量。"""
    # 帧内能量尺度
    scale = {}
    for f in frames:
        es = [x[4] for r in rows if r["frame"] == f for x in (r.get("slots") or []) if len(x) > 4]
        scale[f] = float(np.percentile(es, 95)) if es else 1.0
    k_max = min(128, max(len(r["slots"]) for r in rows))   # 计算上限：按能量取前 128 块
    blocks = np.zeros((len(rows), k_max, 8), np.float32)
    mask = np.zeros((len(rows), k_max), np.float32)
    setf = np.zeros((len(rows), 6), np.float32)
    for i, r in enumerate(rows):
        s = r["slots"] or []
        sc = max(1e-6, scale[r["frame"]])
        cells = {}
        s = sorted(s, key=lambda z: -z[4])[:k_max]
        for j, (src, rr, bh, bw, e, b) in enumerate(s):
            blocks[i, j, 0] = np.log1p(max(0.0, e) / sc * 100.0)
            blocks[i, j, 1] = np.log1p(max(0.0, b))
            blocks[i, j, 2 + SRC.get(src, 0)] = 1.0
            blocks[i, j, 5] = bh / NB
            blocks[i, j, 6] = bw / NB
            blocks[i, j, 7] = 1.0 if (rr, bh, bw) in cells else 0.0
            cells[(rr, bh, bw)] = 1
            mask[i, j] = 1.0
        k = max(1, len(s))
        es = [x[4] / sc for x in s] if s else [0.0]
        bs = [x[5] for x in s] if s else [0]
        uniq_cells = len({(x[1], x[2], x[3]) for x in s}) if s else 1
        setf[i] = [np.log1p(len(s)), np.log1p(sum(bs)), float(np.mean(es)), float(np.max(es)),
                   1.0 - uniq_cells / k, len({x[0] for x in s}) if s else 0]
    return (torch.from_numpy(blocks), torch.from_numpy(mask), torch.from_numpy(setf))


class SetScorer(nn.Module):
    def __init__(self, bdim=8, h=32, sdim=6):
        super().__init__()
        self.blk = nn.Sequential(nn.Linear(bdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.att = nn.Sequential(nn.Linear(h, 16), nn.Tanh(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(3 * h + sdim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m, s):
        z = self.blk(x)                       # (N,K,h)
        mm = m.unsqueeze(-1)
        cnt = mm.sum(1).clamp(min=1.0)
        mean = (z * mm).sum(1) / cnt
        mx = (z.masked_fill(mm == 0, -1e9)).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        a = self.att(z).masked_fill(mm == 0, -1e9)
        w = torch.softmax(a, dim=1)
        att = (z * w).sum(1)
        return self.head(torch.cat([mean, mx, att, s], dim=1)).squeeze(-1)


def conc(pred, true):
    n = len(pred)
    if n < 2:
        return None
    num = den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dt = true[i] - true[j]
            if dt == 0:
                continue
            dp = pred[i] - pred[j]
            den += 1
            num += 0.5 if dp == 0 else (1.0 if (dt > 0) == (dp > 0) else 0.0)
    return None if den == 0 else num / den


def main():
    d = json.load(open(PATH, encoding="utf-8"))
    rows = [r for r in d["rows"] if "soft_f1" in r]
    frames = sorted({r["frame"] for r in rows})
    y = np.array([r["soft_f1"] for r in rows], np.float32)
    fidx = np.array([r["frame"] for r in rows])
    layers = np.array([r["layer"] for r in rows])
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    X, M, S = build(rows, frames)
    print(f"样本 {len(rows)}｜帧 {len(frames)}｜块张量 {tuple(X.shape)}")

    n = len(frames); step = n // 5
    folds = [set(frames[k * step:(k + 1) * step]) for k in range(5)]
    pred = np.full(len(rows), np.nan)
    torch.manual_seed(0)

    for fi, te in enumerate(folds):
        te_m = np.array([f in te for f in fidx])
        tr_m = ~te_m
        if tr_m.sum() < 100:
            continue
        net = SetScorer()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xtr, Mtr, Str = X[torch.from_numpy(tr_m)], M[torch.from_numpy(tr_m)], S[torch.from_numpy(tr_m)]
        ytr = torch.from_numpy(y[tr_m])
        ftr = fidx[tr_m]
        # 帧内成对索引
        pairs = []
        for f in sorted(set(ftr.tolist())):
            idx = np.where(ftr == f)[0]
            if len(idx) < 2:
                continue
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    pairs.append((idx[a], idx[b]))
        pairs = np.array(pairs, np.int64)
        for ep in range(80):
            net.train()
            opt.zero_grad()
            out = net(Xtr, Mtr, Str)
            pi, pj = torch.from_numpy(pairs[:, 0]), torch.from_numpy(pairs[:, 1])
            gt = ytr[pi] - ytr[pj]
            keep = gt.abs() > 1e-6
            if keep.sum() > 0:
                pi, pj, gt = pi[keep], pj[keep], gt[keep]
                diff = out[pi] - out[pj]
                rank_loss = torch.clamp(0.02 - torch.sign(gt) * diff, min=0).mean()
            else:
                rank_loss = torch.zeros(())
            mse = ((out - ytr) ** 2).mean()
            (rank_loss + 0.1 * mse).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred[te_m] = net(X[torch.from_numpy(te_m)], M[torch.from_numpy(te_m)], S[torch.from_numpy(te_m)]).numpy()
        print(f"  fold {fi+1}: train {int(tr_m.sum())} test {int(te_m.sum())} 完成", flush=True)

    ok = ~np.isnan(pred)
    cs, hits, gains, regs = [], [], [], []
    for f in frames:
        m = ok & (fidx == f)
        if m.sum() < 2:
            continue
        c = conc(pred[m], y[m])
        if c is not None:
            cs.append(c)
        for L in LAYERS:
            mm = m & (layers == L)
            b = base.get((f, L))
            if b is None or mm.sum() < 2:
                continue
            tl, pl = y[mm], pred[mm]
            ip, io = int(np.argmax(pl)), int(np.argmax(tl))
            hits.append(1.0 if ip == io else 0.0)
            gains.append(float(tl[ip]) - b)
            regs.append(float(tl[io]) - float(tl[ip]))
    gain, regret = float(np.mean(gains)), float(np.mean(regs))
    capture = gain / (gain + regret) if (gain + regret) > 0 else None
    res = {"n": int(ok.sum()), "frames": len(frames),
           "concordance": round(float(np.median(cs)), 3), "hit_rate": round(float(np.mean(hits)), 3),
           "gain": round(gain, 4), "regret": round(regret, 4),
           "capture": round(capture, 3) if capture is not None else None,
           "params": sum(p.numel() for p in SetScorer().parameters())}
    res["verdict"] = ("pass" if capture and capture >= 0.70 else
                      "marginal" if capture and capture >= 0.60 else "fail")
    print(json.dumps(res, ensure_ascii=False))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT)


if __name__ == "__main__":
    main()

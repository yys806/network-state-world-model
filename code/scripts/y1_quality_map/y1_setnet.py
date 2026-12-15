#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.2 阶梯第 3 级：置换不变集合网（DeepSets）——**纯准确度**验收。

口径（C47 后）：U 只估"内容新鲜的一组块"的质量，不与任何基线比高低。
本脚本只做一件事：和上一级 GBDT 报同样的四条准确度，看集合网是否更准/更稳。

结构（按 Wagstaff 2019：隐维必须 ≥ 最大集合基数，故隐维取 64 起）：
    每块特征 phi：8 → h → h
    池化：sum / mean / max 三种拼接（3h）
    帧级上下文（2 维）与池化结果拼接 → MLP → 标量
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

if __package__:
    from .run_paths import RESULTS, checked_output, run_directory
else:
    from run_paths import RESULTS, checked_output, run_directory

OLD = RESULTS / "s9v2/m200v3_5layer.json"
NEW = RESULTS / "s9v4/s1b_labels.json"
CONTEXT = RESULTS / "s9v3/frame_ctx.json"
SRC_IDX = {"V": 0, "R": 1, "D": 2}
BUDGET = {"20k": 20000, "40k": 40000, "60k": 60000, "120k": 120000}
H = 64          # 隐维 ≥ 最大集合基数（26）；不用 32 以下
EPOCHS = 220
LR = 3e-3
BATCH = 64


def load():
    context = json.loads(CONTEXT.read_text(encoding="utf-8"))["rows"]
    rows = []
    for src in (OLD, NEW):
        d = json.load(open(src, encoding="utf-8"))
        for r in d["rows"]:
            if not r.get("slots"):
                continue
            f = int(r["frame"])
            if str(f) not in context:
                continue          # 没有帧级上下文就不进（不用 0 填充，防帧段泄漏）
            r["frame"] = f
            r["soft_f1"] = float(r["soft_f1"])
            if "budget" not in r:
                r["budget"] = BUDGET[str(r["layer"])]
            rows.append(r)
    return rows


def blocks(row):
    """每块 7 维：源 one-hot(3) + 能量 + 字节 + 空间行 + 空间列（全部行内可得）。

    🔴 slot 六元组语义（2026-12-13 核实，见 2.8.9 与 C52）：
       s[0]=源类型  s[1]=源行号(1..6)  s[2]=空间行(0..4)  s[3]=空间列(0..14)
       s[4]=能量  s[5]=字节
    空间坐标必须取 s[2]/s[3]；取 s[1] 会把源行号当空间行，丢一维空间信息。
    """
    out = []
    for s in row["slots"]:
        if not (0 <= s[2] < 5 and 0 <= s[3] < 15):
            raise ValueError(f"空间坐标越界，slot 语义可疑：{s}")
        oh = [0.0, 0.0, 0.0]
        oh[SRC_IDX[str(s[0])]] = 1.0
        out.append(oh + [float(s[4]), float(s[5]), float(s[2]), float(s[3])])
    return np.array(out, float)


class SetNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(7, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * H + 2, H), nn.ReLU(),
                                  nn.Linear(H, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, mask, extra):
        h = self.phi(x) * mask.unsqueeze(-1)
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        pooled = torch.cat([h.sum(1), h.sum(1) / cnt,
                            h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values],
                           dim=1)
        return self.head(torch.cat([pooled, extra], dim=1)).squeeze(-1)


def pad(rows):
    n = max(len(blocks(r)) for r in rows)
    X = np.zeros((len(rows), n, 7), np.float32)
    M = np.zeros((len(rows), n), np.float32)
    E = np.zeros((len(rows), 2), np.float32)
    Y = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        b = blocks(r)
        X[i, :len(b)] = b
        M[i, :len(b)] = 1
        # 只用**真实可用**的两项；此前按 ego_speed/turn_intensity 取值恒为 0（键名不符），
        # 等于两维恒零假特征，已删除（见 2.7.4 记录）。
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
    return {
        "GA_frame_spearman_median": round(float(np.median(within)), 4),
        "GB_mae": round(float(err.mean()), 4),
        "GC_cross_frame_spearman": round(float(cross), 4),
        "GD_mae_by_k": {str(a): round(b, 4) for a, b in sorted(by_k.items())},
        "GD_worst_k": max(by_k.values()) if by_k else None,
    }


def train_final(rows, output=None):
    """用全部样本训练最终 U，并保存权重 + 标准化参数（跨场景测试时一次不重训）。"""
    X, M, E, Y = pad(rows)
    torch.manual_seed(0)
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    emu, esd = E.mean(0), E.std(0) + 1e-6
    Xn, En = (X - mu) / sd, (E - emu) / esd
    net = SetNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    lossf = nn.MSELoss()
    xt, mt, et, yt = map(torch.from_numpy, (Xn, M, En, Y))
    n = len(rows)
    for ep in range(EPOCHS * 5 // 4):        # 全量样本比单折多 25%，轮数同比
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(net(xt[idx], mt[idx], et[idx]), yt[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(xt, mt, et).numpy()
    output = checked_output(output) if output else run_directory("y1-setnet") / "u_final.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "emu": emu, "esd": esd,
                "hidden": H, "n_frames": int(n),
                # 🔴 特征构造必须随权重一起保存，否则下游脚本会各自用不同的分母（曾致 2.47 倍放大）
                "n_max": int(X.shape[1]), "budget_scale": 120000.0,
                "block_dim": 7}, output)
    res = {"n_rows": n, "train_mae_in_sample": round(float(np.abs(pred - Y).mean()), 4),
           "note": "in-sample MAE 只作健全性检查，不代表泛化；泛化以 2.7.1 的按帧 CV 为准"}
    print(json.dumps(res, ensure_ascii=False))
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = checked_output(args.out) if args.out else None
    torch.set_num_threads(2)          # 低资源：只用 2 个线程
    if args.final:
        rows = load()
        print(f"[final] 样本 {len(rows)} 条")
        train_final(rows, output)
        return 0
    rows = load()
    print(f"样本 {len(rows)} 条，帧 {len({r['frame'] for r in rows})}")
    X, M, E, Y = pad(rows)
    g = np.array([r["frame"] for r in rows])

    from sklearn.model_selection import GroupKFold
    oof = np.full(len(rows), np.nan)
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, Y, groups=g), 1):
        torch.manual_seed(fold)
        net = SetNet()
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
        lossf = nn.MSELoss()
        # 只在训练折上拟合标准化参数（避免用验证折信息）
        mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
        sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xn = (X - mu) / sd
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
                loss = lossf(net(xt[idx], mt[idx], et[idx]), yt[idx])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            oof[te] = net(xv, mv, ev).numpy()
        print(f"  fold {fold} 完，验证 MAE={np.abs(oof[te]-Y[te]).mean():.4f}", flush=True)

    if not np.isfinite(oof).all():
        raise RuntimeError("折外预测不完整")
    n_par = sum(p.numel() for p in SetNet().parameters())
    res = {"n_rows": len(rows), "n_frames": len({r["frame"] for r in rows}),
           "n_params": n_par, "hidden": H, "epochs": EPOCHS,
           "split": "按帧 GroupKFold(5)，折外预测",
           "accuracy": metrics(rows, oof)}
    output = output or run_directory("y1-setnet") / "u_estimator_setnet.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

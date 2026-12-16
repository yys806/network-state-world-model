#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D1 三关体检：qresid_v2.json（240 帧 × 24 采样）

关一 信噪比：每帧 24 采样按奇偶分两半，各半最优组合（组集合）的 Jaccard 中位，
            与「同帧跨半随机配对」的零假设比。
关二 上界：一半挑最优组合，在另一半找最像的组合，看它的 F1 相对另一半均值的增益，
          再除以「另一半里最优组合」的可达上限 → 上界捕获率。
关三 可学性：先用组能量线性解释软 F1，扣掉后，用非能量特征（组数/块数/字节/距离）
            做 5 折（按帧分组，防同帧泄漏）预测残差，报 OOF R²，并给同帧打乱标签的零分布。

判据（跑前定死）：
  关一 过：J_obs 中位 ≥ 0.30 且 ≥ 2×零假设中位，Wilcoxon p<0.01
  关二 过：上界捕获率 ≥ 0.30
  关三 过：残差 OOF R² ≥ 0.10 且高于零分布 95 分位
三关全过才立 g。
"""
import json, sys
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from scipy.stats import wilcoxon

NB_H, NB_W = 5, 15          # 块网格（每层 5×15，6 层共 450 块）
RNG = np.random.default_rng(20261202)


def jac(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def parse(g):
    _, r, c = g.split('_')
    return int(r[1:]), int(c[1:])


def dist_mean(groups):
    if not groups:
        return 0.0
    return float(np.mean([np.hypot(3 * r + 1.5 - NB_H / 2, 3 * c + 1.5 - NB_W / 2)
                          for r, c in map(parse, groups)]))


def feats(frame, s):
    ge = frame['group_energy']
    gs = s['groups']
    e = np.array([ge[g] for g in gs if g in ge], dtype=float)
    energy = [e.sum() if e.size else 0.0, e.mean() if e.size else 0.0, e.max() if e.size else 0.0]
    non = [len(gs), s['k'], s['used'] / 1e5, dist_mean(gs)]
    return energy, non


def main(path):
    d = json.load(open(path, encoding='utf-8'))
    D = d['data']
    print(f"帧数 {len(D)}，每帧采样 {d['samples']}，起始帧 {d['start']}")

    # ---------- 描述统计 ----------
    base = np.array([f['base_f1'] for f in D])
    allf = np.array([s['f1'] for f in D for s in f['samples']])
    wstd, gap, means = [], [], []
    for f in D:
        v = np.array([s['f1'] for s in f['samples']])
        wstd.append(v.std(ddof=1)); gap.append(v.max() - v.min()); means.append(v.mean())
    wstd, gap, means = map(np.array, (wstd, gap, means))
    print(f"基线软F1 中位 {np.median(base):.4f}；采样软F1 均值 {allf.mean():.4f} 标准差 {allf.std(ddof=1):.4f}")
    print(f"帧内采样 F1 标准差 中位 {np.median(wstd):.4f}；帧内极差 中位 {np.median(gap):.4f}；帧间均值标准差 {means.std(ddof=1):.4f}")

    # ---------- 关一 ----------
    jobs, jnull, wins = [], [], 0
    for f in D:
        S = f['samples']
        if len(S) != 24:
            continue
        A, B = S[0::2], S[1::2]
        ba = max(A, key=lambda s: s['f1']); bb = max(B, key=lambda s: s['f1'])
        jo = jac(ba['groups'], bb['groups'])
        jn = float(np.mean([jac(a['groups'], b['groups']) for a in A for b in B]))
        jobs.append(jo); jnull.append(jn)
        wins += jo > jn
    jobs, jnull = np.array(jobs), np.array(jnull)
    stat, p = wilcoxon(jobs, jnull, alternative='greater')
    print(f"\n关一 信噪比：J_obs 中位 {np.median(jobs):.3f}（均值 {jobs.mean():.3f}）"
          f" | 零假设中位 {np.median(jnull):.3f}（均值 {jnull.mean():.3f}）")
    print(f"  逐帧优于零假设 {wins}/{len(jobs)}；Wilcoxon p={p:.3g}；比值 {np.median(jobs)/max(np.median(jnull),1e-9):.2f}×")
    g1 = (np.median(jobs) >= 0.30) and (np.median(jobs) >= 2 * np.median(jnull)) and (p < 0.01)
    print(f"  关一判定：{'过' if g1 else '不过'}")

    # ---------- 关二 ----------
    gains, ceils, hits = [], [], []
    for f in D:
        S = f['samples']
        if len(S) != 24:
            continue
        g_dirs, c_dirs = [], []
        for A, B in ((S[0::2], S[1::2]), (S[1::2], S[0::2])):
            best = max(A, key=lambda s: s['f1'])
            m = max(B, key=lambda s: jac(best['groups'], s['groups']))   # 最像组合
            mb = np.mean([s['f1'] for s in B])
            g_dirs.append(m['f1'] - mb)
            c_dirs.append(max(s['f1'] for s in B) - mb)
        gains.append(np.mean(g_dirs)); ceils.append(np.mean(c_dirs))
    gains, ceils = np.array(gains), np.array(ceils)
    cap = gains / np.maximum(ceils, 1e-9)
    print(f"\n关二 上界：迁移增益 中位 {np.median(gains):.4f}（均值 {gains.mean():.4f}）"
          f" | 帧内可达上限 中位 {np.median(ceils):.4f}（均值 {ceils.mean():.4f}）")
    print(f"  上界捕获率 中位 {np.median(cap):.3f}（均值 {cap.mean():.3f}）；增益>0 的帧 {int((gains>0).sum())}/{len(gains)}")
    g2 = np.median(cap) >= 0.30
    print(f"  关二判定：{'过' if g2 else '不过'}")

    # ---------- 关三 ----------
    Xe, Xn, y, grp = [], [], [], []
    for f in D:
        for s in f['samples']:
            e, n = feats(f, s)
            Xe.append(e); Xn.append(n); y.append(s['f1']); grp.append(f['frame'])
    Xe, Xn, y, grp = map(np.asarray, (Xe, Xn, y, grp))
    frames = np.unique(grp)

    def oof(feat_e, feat_n, target, residualize=True, seed=None):
        t = target.copy()
        rng = np.random.default_rng(seed) if seed is not None else None
        if residualize and rng is not None:      # 零假设：同帧内打乱标签
            order = np.argsort(grp, kind='stable')
            t = t.copy()
            for fr in frames:
                idx = np.where(grp == fr)[0]
                t[idx] = rng.permutation(t[idx])
        pred_e = np.zeros_like(t); pred_n = np.zeros_like(t)
        gkf = GroupKFold(n_splits=5)
        for tr, va in gkf.split(feat_n, t, groups=grp):
            me = LinearRegression().fit(feat_e[tr], t[tr])
            pred_e[va] = me.predict(feat_e[va])
            res_tr = t[tr] - me.predict(feat_e[tr])
            mn = LinearRegression().fit(feat_n[tr], res_tr)
            pred_n[va] = mn.predict(feat_n[va])
        res = t - pred_e
        r2_e = 1 - ((t - pred_e) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        r2_n = 1 - ((res - pred_n) ** 2).sum() / ((res - res.mean()) ** 2).sum()
        return r2_e, r2_n

    r2_e, r2_n = oof(Xe, Xn, y)
    print(f"\n关三 可学性：能量线性项对软F1 OOF R² {r2_e:.4f}")
    print(f"  扣能量后，非能量特征对残差 OOF R² {r2_n:.4f}")
    # 直接（不扣能量）参考：非能量单独预测 F1
    gkf = GroupKFold(n_splits=5)
    pred = np.zeros_like(y)
    for tr, va in gkf.split(Xn, y, groups=grp):
        m = LinearRegression().fit(Xn[tr], y[tr])
        pred[va] = m.predict(Xn[va])
    r2_direct = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    for tr, va in gkf.split(Xn, y, groups=grp):
        m = LinearRegression().fit(np.hstack([Xe[tr], Xn[tr]]), y[tr])
        pred[va] = m.predict(np.hstack([Xe[va], Xn[va]]))
    r2_all = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"  参考：非能量单独预测 F1 R² {r2_direct:.4f}；能量+非能量联合 R² {r2_all:.4f}")
    nulls = [oof(Xe, Xn, y, seed=1000 + i)[1] for i in range(200)]
    nulls = np.array(nulls)
    print(f"  零分布（同帧打乱标签 200 次）：均值 {nulls.mean():.4f}，95 分位 {np.percentile(nulls,95):.4f}，最大 {nulls.max():.4f}")
    g3 = (r2_n >= 0.10) and (r2_n > np.percentile(nulls, 95))
    print(f"  关三判定：{'过' if g3 else '不过'}")

    print(f"\n三关汇总：关一 {'PASS' if g1 else 'FAIL'} / 关二 {'PASS' if g2 else 'FAIL'} / 关三 {'PASS' if g3 else 'FAIL'}"
          f" → {'g 立项' if (g1 and g2 and g3) else 'g 不立项'}")


if __name__ == '__main__':
    from pathlib import Path
    default = Path(__file__).resolve().parents[2] / 'artifacts/legacy/pijwm/qresid_v2.json'
    main(sys.argv[1] if len(sys.argv) > 1 else str(default))

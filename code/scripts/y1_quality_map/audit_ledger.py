# -*- coding: utf-8 -*-
"""1.2.1 账本审计：按 Gemini 规格算六项指标"""
import json, sys
import numpy as np

rows = json.load(open(sys.argv[1]))["rows"]
BUDGETS = [5120, 10240, 20480, 40960]
CAP = 25000          # 每子时隙比特
SLOTS = 8


def knapsack_ub(sizes, energies, budget, bin_b=256):
    """能量背包上界（按字节分箱 DP），返回最大可获能量"""
    cap = budget // bin_b
    if cap <= 0: return 0.0
    w = [max(1, int(np.ceil(s / bin_b))) for s in sizes]
    dp = np.zeros(cap + 1)
    for wi, ei in zip(w, energies):
        if wi > cap: continue
        for c in range(cap, wi - 1, -1):
            v = dp[c - wi] + ei
            if v > dp[c]: dp[c] = v
    return float(dp[cap])


def greedy(sizes, energies, budget, key):
    order = sorted(range(len(sizes)), key=lambda i: -key(i))
    sel, used = [], 0
    for i in order:
        if used + sizes[i] <= budget:
            sel.append(i); used += sizes[i]
    return sel, used


def simulate_miss(sel, sizes, energies, budget, blocked):
    """去先知：按能量序发送，装不进本槽就跳过；被挡的槽容量 0"""
    order = sorted(sel, key=lambda i: -energies[i])
    remaining = {i: sizes[i] * 8 for i in sel}
    used = 0
    for slot in range(SLOTS):
        cap = 0 if slot in blocked else CAP
        cap = min(cap, budget * 8 - used)
        acc = 0
        for i in order:
            if remaining[i] <= 0: continue
            if acc >= cap: break
            send = min(remaining[i], cap - acc)
            remaining[i] -= send; acc += send
        used += acc
    done = {i for i in sel if remaining[i] <= 0}
    miss = [i for i in sel if i not in done]
    e_total = sum(energies[i] for i in sel)
    e_miss = sum(energies[i] for i in miss)
    return len(miss) / max(len(sel), 1), (e_miss / e_total if e_total > 0 else 0.0)


print(f"{'预算':>7s} {'挡槽':>3s} {'触顶率':>7s} {'Jaccard':>8s} {'ΔE%':>7s} {'碎片率':>7s} {'P_miss':>7s} {'作废率':>7s} 判定")
verdicts = {}
for B in BUDGETS:
    for nb in range(0, 4):
        jac, de, frag, pmiss, waste, hit = [], [], [], [], [], []
        for r in rows:
            sizes, energies = r["sizes"], r["energies"]
            sE, usedE = greedy(sizes, energies, B, lambda i: energies[i])
            sD, usedD = greedy(sizes, energies, B, lambda i: energies[i] / max(sizes[i], 1))
            if not sE or not sD: continue
            jac.append(len(set(sE) & set(sD)) / len(set(sE) | set(sD)))
            ub = knapsack_ub(sizes, energies, B)
            eD = sum(energies[i] for i in sD); eE = sum(energies[i] for i in sE)
            de.append((eD - eE) / ub if ub > 0 else 0.0)
            blocked = set(np.random.default_rng(nb + B).choice(SLOTS, nb, replace=False)) if nb else set()
            pm, em = simulate_miss(sE, sizes, energies, B, blocked)
            pmiss.append(pm)
            sent = sum(sizes[i] for i in sE) * 8
            frag.append(max(0.0, (B * 8 - min(sent, B * 8))) / (B * 8))
            waste.append(em)
            hit.append(1.0 if usedE > 0.95 * B else 0.0)
        if not jac: continue
        m = lambda x: float(np.mean(x))
        sig_share = "✅有信号" if (m(de) >= 0.10 or m(jac) < 0.70) else ("⚠️弱" if m(de) >= 0.03 or m(jac) < 0.85 else "❌可删")
        sig_pmiss = "✅有信号" if (m(pmiss) >= 0.15 and m(waste) >= 0.10) else ("⚠️弱" if m(pmiss) >= 0.05 else "❌可删")
        print(f"{B//1024:5d}kB {nb:3d} {m(hit):7.0%} {m(jac):8.3f} {m(de):+7.1%} {m(frag):7.1%} {m(pmiss):7.1%} {m(waste):7.1%} {sig_share} / {sig_pmiss}")
        verdicts[(B, nb)] = (m(de), m(jac), m(pmiss), m(waste))

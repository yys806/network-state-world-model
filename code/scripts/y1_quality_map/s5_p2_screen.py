#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.5.2 P2 零成本预筛：收紧预算能否造出决策空间（纯 CPU，不开机）。

对每帧、每档预算、每个候选 k：账本抽 32 次交付 → 代理算 ΔsoftF1 → 得 Ê[U|k]、ĈVaR|k。
预筛闸：headroom_mean ≥ 0.02 且 headroom_cvar ≥ 0.02。
输出 results/s9v3/s5_p2_screen.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(_repo / "code/artifacts/experiments/legacy-replay/code"))
from delivery_ledger import DeliveryLedger, Token
from proxy_np import Proxy

P = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3")
FRAMES = range(200, 240)
BUDGETS = {"B20": 20_000}  # 12 kB 不在账本允许集内（C36），本轮不做
DRAWS = 32
SERVICE = dict(M=1, p=0.05, c=40_000, delay_slots=0, mode="indep", enc_delay=0, L=8)
LAYER = "40k"
SET_FEATS = ["M", "p", "k", "n_ego", "n_veh", "n_rsu", "n_drone", "bytes",
             "src_frac_max", "n_src", "n_src_missing", "ego_present",
             "bytes_over_budget", "k_over_ref"]
FRAME_FEATS = ["k_ref", "bytes_ref", "energy_p95", "energy_med", "n_src_cand",
               "speed_mean", "speed_max", "n_agents", "yaw_rate_abs"]


def main() -> int:
    gen = json.load(open(f"{P}/s9_age_merged.json", encoding="utf-8"))
    ctx = json.load(open(f"{P}/frame_ctx.json", encoding="utf-8"))["rows"]
    proxy = Proxy(f"{P}/proxy_mdelta.json")

    cand = {}
    for r in gen["zero_rows"]:
        if str(r.get("layer")) != LAYER:
            continue
        f = int(r["frame"])
        if f in FRAMES and str(r.get("kind")) == "greedy":
            cand[f] = [(s[0], int(s[1]), int(s[2]), int(s[3]), int(s[5])) for s in r["slots"]]

    def feats(on_time, sent_k, k_ref, budget, frame):
        c = ctx.get(str(frame)) or ctx.get(frame) or {}
        t = Counter(x[0] for x in on_time)
        by_src = Counter((x[0], x[1]) for x in on_time)
        bytes_on = sum(x[4] for x in on_time)
        srcs_sent = {(x[0], x[1]) for x in cand[frame][:sent_k]}
        srcs_got = set(by_src)
        v = [SERVICE["M"], SERVICE["p"], len(on_time), t["E"], t["V"], t["R"], t["D"], bytes_on,
             (max(by_src.values()) / len(on_time)) if on_time else 0.0,
             len(by_src), len(srcs_sent - srcs_got), int(t["E"] > 0),
             bytes_on / budget, len(on_time) / max(k_ref, 1)]
        v += [float(c.get(x, 0) or 0) for x in FRAME_FEATS]
        v += [len(on_time), 0, 0, 0]
        return v

    out = {}
    for name, budget in BUDGETS.items():
        per_frame = []
        for f in FRAMES:
            blocks = cand.get(f)
            if not blocks:
                continue
            k_ref = len(blocks)
            kmax = 0
            acc = 0
            for b in blocks:
                if acc + b[4] > budget:
                    break
                acc += b[4]
                kmax += 1
            kmax = max(kmax, 1)
            means, cvars, ks = [], [], []
            for k in range(1, kmax + 1):
                sub = blocks[:k]
                toks = [Token(sequence=f"f{f}", source_id=b[1], observation=f,
                              spatial_id=f"{b[2]}.{b[3]}", codec=b[0], n_bytes=b[4])
                        for b in sub]
                id2blk = {t.id: b for t, b in zip(toks, sub)}
                vals = []
                for d in range(DRAWS):
                    led = DeliveryLedger(toks, budget_bytes=budget, seed=f * 1000 + k * 37 + d,
                                         **SERVICE)
                    r = led.step([t.id for t in toks], tokens=toks, t_obs=f)
                    got = [id2blk[i] for i in r.on_time_ids if i in id2blk]
                    vals.append(float(proxy.predict(np.array([feats(got, k, k_ref, budget, f)]))[0]))
                vals = np.array(vals)
                means.append(vals.mean())
                cvars.append(np.sort(vals)[:max(1, DRAWS // 10)].mean())
                ks.append(k)
            a1 = 0  # k = kmax 对应 A1（按预算装满）
            per_frame.append({
                "frame": f, "kmax": kmax,
                "mean_a1": float(means[a1]),
                "headroom_mean": float(max(means) - means[a1]),
                "cvar_a1": float(cvars[a1]),
                "headroom_cvar": float(max(cvars) - cvars[a1]),
                "k_argmax_mean": int(ks[int(np.argmax(means))]),
                "k_argmax_cvar": int(ks[int(np.argmax(cvars))]),
            })
        hm = np.array([x["headroom_mean"] for x in per_frame])
        hc = np.array([x["headroom_cvar"] for x in per_frame])
        out[name] = {
            "budget": budget, "n_frames": len(per_frame),
            "headroom_mean_median": float(np.median(hm)),
            "headroom_mean_p90": float(np.percentile(hm, 90)),
            "headroom_cvar_median": float(np.median(hc)),
            "headroom_cvar_p90": float(np.percentile(hc, 90)),
            "k_argmax_mean_median": int(np.median([x["k_argmax_mean"] for x in per_frame])),
            "kmax_median": int(np.median([x["kmax"] for x in per_frame])),
            "gate": {"need": 0.02,
                     "pass": bool(np.median(hm) >= 0.02 and np.median(hc) >= 0.02)},
            "per_frame_sample": per_frame[:5],
        }
        print(f"{name}: budget={budget} kmax中位={out[name]['kmax_median']} "
              f"headroom_mean 中位={out[name]['headroom_mean_median']:.4f} "
              f"p90={out[name]['headroom_mean_p90']:.4f} | "
              f"headroom_cvar 中位={out[name]['headroom_cvar_median']:.4f} "
              f"| 预筛{'过' if out[name]['gate']['pass'] else '不过'}")

    json.dump(out, open(f"{P}/s5_p2_screen.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("写出", f"{P}/s5_p2_screen.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

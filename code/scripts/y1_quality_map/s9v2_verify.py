# -*- coding: utf-8 -*-
"""独立复算：不 import s9v2_eval，独立实现指标，核对集合网/GBDT 的捕获率。

判据（与 2.2.2 一致）：两脚本同一数字（±0.001）才算可写。
额外输出：分层一致率，用于判断「跨层混算」是否压低了 GBDT 的一致率。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys

import numpy as np

DATA = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v2/m200v3_5layer.json")
PRED = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v2/m200v3_5layer_eval_pred.npz")
FIN = ("20k", "40k", "60k", "120k")


def concordance(p, y):
    """Kendall 型一致率：只看标签不同的对，平局算 0.5。"""
    n = p.size
    if n < 2:
        return np.nan
    dy = y[:, None] - y[None, :]
    dp = p[:, None] - p[None, :]
    iu = np.triu_indices(n, 1)
    dy, dp = dy[iu], dp[iu]
    nz = dy != 0
    if not nz.any():
        return np.nan
    dy, dp = dy[nz], dp[nz]
    s = np.sign(dy) * np.sign(dp)
    return float((np.sum(s > 0) + 0.5 * np.sum(s == 0)) / dy.size)


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("valid", True) and r["layer"] in FIN and "soft_f1" in r]
    z = np.load(PRED)
    y, fr, ly = z["y"], z["frame"], z["layer"]
    assert len(rows) == y.size, f"行数不符 {len(rows)} vs {y.size}"
    # 逐行核对：npz 的 y/frame/layer 必须与 JSON 同序
    for i, r in enumerate(rows):
        if int(r["frame"]) != int(fr[i]) or r["layer"] != str(ly[i]) or abs(r["soft_f1"] - float(y[i])) > 1e-6:
            raise SystemExit(f"行序不一致，首处 i={i}")
    base = {(r["frame"], r["layer"]): r["soft_f1"] for r in rows if r["kind"] == "greedy"}
    out = {}
    for name, key in (("setnet", "pred_sn"), ("gbdt", "pred_gb")):
        p = z[key]
        cs, cs_L, gains, regs, hits = [], {L: [] for L in FIN}, [], [], []
        for f in np.unique(fr):
            m = np.isfinite(p) & (fr == f)
            if m.sum() >= 2:
                c = concordance(p[m], y[m])
                if np.isfinite(c):
                    cs.append(c)
            for L in FIN:
                mm = m & (ly == L)
                b = base.get((int(f), L))
                if b is None or mm.sum() < 2:
                    continue
                pl, tl = p[mm], y[mm]
                if mm.sum() >= 2:
                    cL = concordance(pl, tl)
                    if np.isfinite(cL):
                        cs_L[L].append(cL)
                ip, io = int(np.argmax(pl)), int(np.argmax(tl))
                gains.append(float(tl[ip]) - b)
                regs.append(float(tl[io]) - float(tl[ip]))
                hits.append(1.0 if ip == io else 0.0)
        g, r_ = float(np.mean(gains)), float(np.mean(regs))
        out[name] = {"concordance": round(float(np.median(cs)), 3),
                     "concordance_by_layer": {L: round(float(np.median(v)), 3) if v else None
                                              for L, v in cs_L.items()},
                     "hit_rate": round(float(np.mean(hits)), 3),
                     "gain": round(g, 4), "regret": round(r_, 4),
                     "capture": round(g / (g + r_), 3) if g + r_ > 0 else None,
                     "n_pairs": len(gains)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(PRED.replace("_pred.npz", "_verify.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

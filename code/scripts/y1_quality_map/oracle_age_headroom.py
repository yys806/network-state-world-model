"""上界诊断：年龄信息对"选块"到底有没有价值（只用已有 npz，不重跑实验）。

三件事：
1. oracle 捕获率（按真值 soft_f1 排序）——它在混龄表上能拿到多少；
2. 只有新鲜块(cand)、与全混龄的 oracle 差距——年龄带来的可分辨空间；
3. 模型捕获率离 oracle 还有多远（是"没信息"还是"没学到"）。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3"))
NPZ = BASE / "eval_merged_pred.npz"
JSON = BASE / "eval_merged.json"
OUT = BASE / "oracle_age_headroom.json"


def capture(y, pred):
    """与评估器同口径：(M-G)/(O-G)，M=模型选中的值，G=greedy基线，O=oracle。"""
    m = np.mean([y[i][np.argmax(pred[i])] for i in range(len(y))])
    return m


def main() -> int:
    z = np.load(NPZ, allow_pickle=True)
    frame, layer = z["frame"], z["layer"]
    y, y_zero = z["y"], z["y_zero"]
    pred_sn, pred_gb = z["pred_sn"], z["pred_gb"]
    stale = z["stale_ratio"].astype(float)
    keys = list(zip(frame.tolist(), layer.tolist()))
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)

    rows = []
    for k, idx in groups.items():
        idx = np.array(idx)
        yy = y[idx]
        g = yy.max()          # 该 (帧,层) 内最优候选 = greedy/oracle 参照的上界
        rows.append(dict(frame=int(k[0]), layer=k[1], n=len(idx),
                         oracle_all=float(g),
                         mean_all=float(yy.mean()),
                         max_stale=float(stale[idx].max()),
                         min_stale=float(stale[idx].min())))
    layers = sorted({r["layer"] for r in rows})
    out = {"groups": len(rows), "rows_per_group_median": float(np.median([r["n"] for r in rows]))}

    # oracle 与"只用最不陈旧候选"的对比：若二者几乎相同，说明年龄没有可分辨空间
    diffs = [r["oracle_all"] - r["mean_all"] for r in rows]
    out["oracle_vs_mean_softf1"] = {"mean": float(np.mean(diffs)),
                                    "ci_low": float(np.percentile(diffs, 2.5)),
                                    "ci_high": float(np.percentile(diffs, 97.5))}

    # 逐层 oracle 差距
    per_layer = {}
    for L in layers:
        d = [r["oracle_all"] - r["mean_all"] for r in rows if r["layer"] == L]
        per_layer[L] = {"groups": len(d), "oracle_minus_mean": float(np.mean(d))}
    out["per_layer"] = per_layer

    # 模型 vs oracle：模型选中的值 / oracle
    def sel_mean(pred):
        vals = []
        for k, idx in groups.items():
            idx = np.array(idx)
            vals.append(y[idx][np.argmax(pred[idx])])
        return float(np.mean(vals))

    out["selected_mean"] = {"sn": sel_mean(pred_sn), "gb": sel_mean(pred_gb),
                            "oracle": float(np.mean([r["oracle_all"] for r in rows]))}

    # 年龄是否改变"谁是真最优"：同一 (帧,层) 内 argmax 的年龄是否恒为 0
    argmax_age = []
    for k, idx in groups.items():
        idx = np.array(idx)
        argmax_age.append(int(z["age"][idx][np.argmax(y[idx])]))
    argmax_age = np.array(argmax_age)
    out["oracle_choice_age_hist"] = {int(a): int((argmax_age == a).sum()) for a in np.unique(argmax_age)}
    out["oracle_choice_fresh_share"] = float((argmax_age == 0).mean())

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

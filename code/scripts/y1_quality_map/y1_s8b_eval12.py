#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Y1.8 只补算「S8 内 12 帧」基线，并与已跑完的 40 帧结果合并成最终判决档。

40 帧三个种子的结果直接取自 y1_s8b_eval.py 的运行日志（同一 metrics() 打印），
不再重跑那 22 分钟；12 帧部分按同一协议（blocked CV 5 块 + 3 帧隔离带 + 3 种子）重算。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_setnet import load  # noqa: E402
from y1_s8b_eval import load_s8, run_cv  # noqa: E402

P = Path(str(_repo / "code/artifacts/experiments/legacy-replay"))
OUT = P / "results/s9v4/u_s8b_eval.json"
LOG = Path(str(_repo / "code/artifacts/legacy/y1_s8b_eval.log"))


def parse_r40() -> list:
    """从运行日志里取 40 帧那三个种子的指标（只认日志里逐行打印的 dict）。"""
    rows = []
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("seed "):
            continue
        d = ast.literal_eval(line.split(":", 1)[1].strip())
        rows.append(d)
    # 日志里先后有 [40 帧] 与 [12 帧] 两段；崩溃点在 12 帧开头，故只可能拿到 40 帧的 3 条
    if len(rows) != 3:
        raise SystemExit(f"日志里解析到 {len(rows)} 条 seed 结果，期望 3 条，拒绝继续")
    return rows


def agg(v, k):
    xs = [s[k] for s in v if s[k] is not None]
    return {"mean": round(float(np.mean(xs)), 4), "std": round(float(np.std(xs)), 4)} if xs else None


def main() -> int:
    torch.set_num_threads(2)
    r40 = parse_r40()
    a = load()
    b12 = load_s8("s8_labels.json")
    b40 = load_s8("s8b_labels.json")
    print("[12 帧基线]")
    r12 = run_cv(a, b12)

    keys = ("frame_spearman", "mae", "top1_regret", "top1_hit", "pair_agreement")
    s40 = {k: agg(r40, k) for k in keys}
    s12 = {k: agg(r12, k) for k in keys}
    crit = {"E1_frame_spearman>=0.75": bool(s40["frame_spearman"]["mean"] >= 0.75),
            "E2_top1_hit>=0.50": bool(s40["top1_hit"]["mean"] >= 0.50),
            "E3_pair_agreement>=0.70": bool(s40["pair_agreement"]["mean"] >= 0.70)}
    out = {"n40": len(b40), "n12": len(b12), "frames40": len({r["frame"] for r in b40}),
           "frames12": len({r["frame"] for r in b12}),
           "protocol": "blocked CV 5 连续块 + 块前后 3 采样帧隔离带 + 3 种子；训练=A 全量+S8 训练块",
           "folds_40": r40, "folds_12": r12,
           "summary_40": s40, "summary_12": s12, "criteria": crit,
           "all_pass": all(crit.values())}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"summary_40": s40, "summary_12": s12, "criteria": crit,
                      "all_pass": out["all_pass"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

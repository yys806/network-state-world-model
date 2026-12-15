#!/usr/bin/env python3
"""独立复算 2.3.3 的 holdout AP，验证 seg 切片拼接是否可信。

做法：不依赖 opencood，自己用 tp/fp/gt 复现 eval_final_results 的口径
（对 tp/fp 做 cumsum，无 score 排序），与 s3v233.json 里已报的 split.holdout 对比。

判定：
  差值 ≤ 0.05（AP 抖动）→ 拼接口径可信，2.3.3 的 holdout 数字可用
  差值 > 0.05            → 要么 eval 内部用了 score 排序，要么切片有错，必须查
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[2] / (
    "artifacts/experiments/hermes-yan-20261215/results/2.3.3-artifacts"
)
THS = (0.3, 0.5, 0.7)


class FrameStatsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Expected plain frame statistics, got {module}.{name}")


def load_frame_stats(path):
    with Path(path).open("rb") as stream:
        return FrameStatsUnpickler(stream).load()


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_from(tp, fp, gt):
    if gt <= 0 or len(tp) == 0:
        return float("nan")
    tp = np.asarray(tp, float); fp = np.asarray(fp, float)
    ctp = np.cumsum(tp); cfp = np.cumsum(fp)
    rec = ctp / gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    return voc_ap(rec, prec) * 100.0


def verify(pkl, js):
    d = load_frame_stats(pkl)
    stats, info, is_dev = d["stats"], d["info"], np.array(d["is_dev"], bool)
    reported = json.loads(Path(js).read_text(encoding="utf-8"))["split"]
    checks = []
    if info.keys() != stats.keys() or info.keys() != reported.keys():
        raise ValueError("Saved frame statistics and report have different policies")
    for p, table in info.items():
        # 兼容两种结构：2.3.3 的 info[p] 是 list（每帧一条）；qmap_label 的是 dict（策略名→list）
        if isinstance(table, dict):
            it = table.get("BASE_B180K") or next(iter(table.values()), None)
        else:
            it = table
        dev_flags = np.array([bool(x.get("dev", False)) for x in it], bool)
        if not len(dev_flags) or not np.array_equal(dev_flags, is_dev):
            raise ValueError(f"{p}: development-frame flags do not match the archive")
        for tag, mask in (("all", np.ones(len(it), bool)), ("holdout", ~dev_flags)):
            sel = np.nonzero(mask)[0]
            for th in THS:
                tp, fp = [], []
                for f in sel:
                    a0, a1 = it[f]["seg"][th]
                    tp += list(stats[p][th]["tp"][a0:a1])
                    fp += list(stats[p][th]["fp"][a0:a1])
                gt = int(sum(it[f]["gt"] for f in sel))
                actual = ap_from(tp, fp, gt)
                key = f"AP{round(th * 100)}"
                expected = reported[p][tag][key]
                if not math.isfinite(actual) or not math.isfinite(expected):
                    raise ValueError(f"{p} {tag} {key}: missing or nonfinite AP")
                checks.append({"policy": p, "split": tag, "frames": int(len(sel)), "metric": key,
                               "recomputed": actual, "reported": expected,
                               "abs_diff": abs(actual - expected)})
    if not checks:
        raise ValueError("No saved AP values to compare")
    worst = max(row["abs_diff"] for row in checks)
    return {"checks": checks, "max_abs_diff": worst, "tolerance": 0.05, "passed": worst <= 0.05}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", nargs="?", type=Path, default=ARCHIVE / "s3v233.pkl")
    parser.add_argument("report", nargs="?", type=Path, default=ARCHIVE / "s3v233.json")
    args = parser.parse_args()
    result = verify(args.pkl, args.report)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

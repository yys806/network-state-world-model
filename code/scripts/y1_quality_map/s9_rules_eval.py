# -*- coding: utf-8 -*-
"""S9 规则 AP：读 results/s9/rules/f*.npz，按全局分数排序算各规则 AP（官方 global_sort 同构）。"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import glob
import json
import os
import sys

import numpy as np
from shapely.geometry import Polygon

DIR = sys.argv[1] if len(sys.argv) > 1 else str(_repo / "code/artifacts/experiments/legacy-replay/results/s9/rules")
OUT = os.path.join(DIR, "rules_eval.json")
THS = (0.3, 0.5, 0.7)


def poly(b):
    b = np.asarray(b).reshape(-1, 3)
    p = Polygon(b[:4, :2])
    return p if p.is_valid else p.convex_hull


def iou(a, b):
    i = a.intersection(b).area
    return 0.0 if i <= 0 else i / (a.area + b.area - i)


def voc(rec, prec):
    rec = [0.0] + list(rec) + [1.0]; prec = [0.0] + list(prec) + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)) if rec[i] != rec[i - 1])


def match_frame(boxes, scores, gt, th):
    out = []
    gp = [poly(g) for g in np.asarray(gt)]
    for i in np.argsort(-np.asarray(scores).reshape(-1)):
        p = poly(boxes[i])
        if not gp:
            out.append((float(scores[i]), 0, 1)); continue
        ious = [iou(p, g) for g in gp]
        j = int(np.argmax(ious))
        if ious[j] < th:
            out.append((float(scores[i]), 0, 1))
        else:
            out.append((float(scores[i]), 1, 0)); gp.pop(j)
    return out


def main():
    files = sorted(glob.glob(os.path.join(DIR, "f*.npz")))
    print("files", len(files))
    z0 = np.load(files[0], allow_pickle=True)
    rules = [k[:-6] for k in z0.files if k.endswith("_boxes")]
    res = {r: {} for r in rules}
    gtot = 0
    for th in THS:
        ent = {r: [] for r in rules}
        gtot = 0
        for f in files:
            z = np.load(f, allow_pickle=True)
            gt = z[f"{rules[0]}_gt"]
            gtot += len(gt)
            for r in rules:
                ent[r] += match_frame(z[f"{r}_boxes"], z[f"{r}_scores"], z[f"{r}_gt"], th)
        for r in rules:
            e = sorted(ent[r], key=lambda x: -x[0])
            tps = [x[1] for x in e]; fps = [x[2] for x in e]
            c = 0
            for i, v in enumerate(fps):
                fps[i] += c; c += v
            c = 0
            for i, v in enumerate(tps):
                tps[i] += c; c += v
            res[r][f"AP{int(th*100)}"] = round(100 * voc([t / max(1, gtot) for t in tps],
                                                         [t / (f + t) for t, f in zip(tps, fps)]), 2)
    for r in rules:
        print(f"{r:<12}", res[r])
    out = {"rules": res, "gt_total": gtot, "frames": len(files), "metric": "global_sort"}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", OUT)


if __name__ == "__main__":
    main()

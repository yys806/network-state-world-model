# -*- coding: utf-8 -*-
"""2.0.10 分层对照：按“有无路侧 / GT 密度”分层，看源级差异是否由混杂驱动。

只用已落盘 npz；AP 用全局按分数排序（与帧序无关）作为主口径。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json

import numpy as np
from shapely.geometry import Polygon

SCENES = {
    "s74": str(_repo / "code/artifacts/experiments/legacy-replay/results/s74/two_arms_frames.npz"),
    "s8": str(_repo / "code/artifacts/experiments/legacy-replay/results/s8/two_arms_frames.npz"),
}
ARMS = ("D_f32", "VRD_f32")
THS = (0.5, 0.7)


def pp(b):
    b = np.asarray(b).reshape(-1, 3)
    p = Polygon(b[:4, :2])
    return p if p.is_valid else p.convex_hull


def pg(c):
    p = Polygon(np.asarray(c).reshape(-1, 3)[:, :2])
    return p if p.is_valid else p.convex_hull


def iou(a, b):
    i = a.intersection(b).area
    return 0.0 if i <= 0 else i / (a.area + b.area - i)


def voc(rec, prec):
    rec = [0.0] + list(rec) + [1.0]; prec = [0.0] + list(prec) + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)) if rec[i] != rec[i - 1])


def ap_global(preds, scores, gts, sel, th):
    gp = {}; total = 0
    for i in sel:
        gp[i] = [pg(g) for g in np.asarray(gts[i])]
        total += len(gp[i])
    dets = []
    for i in sel:
        s = np.asarray(scores[i]).reshape(-1)
        for k in range(len(s)):
            dets.append((float(s[k]), i, k))
    dets.sort(key=lambda x: -x[0])
    tp, fp = [], []
    for sc, i, k in dets:
        if not gp[i]:
            fp.append(1); tp.append(0); continue
        p = pp(preds[i][k])
        ious = [iou(p, g) for g in gp[i]]
        j = int(np.argmax(ious))
        if ious[j] < th:
            fp.append(1); tp.append(0)
        else:
            fp.append(0); tp.append(1); gp[i].pop(j)
    if total == 0 or not tp:
        return 0.0
    c = 0
    for i2, v in enumerate(fp):
        fp[i2] += c; c += v
    c = 0
    for i2, v in enumerate(tp):
        tp[i2] += c; c += v
    return 100 * voc([t / total for t in tp], [t / (f + t) for t, f in zip(tp, fp)])


def main():
    out = {}
    for tag, path in SCENES.items():
        z = np.load(path, allow_pickle=True)
        topo = np.asarray(z["D_f32_topo"])
        gts = {a: z[f"{a}_gt"] for a in ARMS}
        n = len(gts["D_f32"])
        nr = topo[:, 2]; gtn = np.array([len(g) for g in gts["D_f32"]])
        strata = {
            "all": list(range(n)),
            "nr>=1": [i for i in range(n) if nr[i] >= 1],
            "nr==0": [i for i in range(n) if nr[i] == 0],
            "GT<=8": [i for i in range(n) if gtn[i] <= 8],
            "GT 9-15": [i for i in range(n) if 9 <= gtn[i] <= 15],
            "GT>=16": [i for i in range(n) if gtn[i] >= 16],
            "nr>=1 & GT<=12": [i for i in range(n) if nr[i] >= 1 and gtn[i] <= 12],
        }
        out[tag] = {}
        for name, sel in strata.items():
            if len(sel) < 10:
                out[tag][name] = {"n": len(sel), "skip": "too few"}
                continue
            row = {"n": len(sel), "gt": int(sum(gtn[i] for i in sel))}
            for th in THS:
                aps = {a: ap_global(z[f"{a}_preds"], z[f"{a}_scores"], gts[a], sel, th) for a in ARMS}
                row[f"AP{int(th*100)}"] = {a: round(v, 2) for a, v in aps.items()}
                row[f"delta{int(th*100)}"] = round(aps["D_f32"] - aps["VRD_f32"], 2)
            out[tag][name] = row
            print(tag, name, json.dumps(row, ensure_ascii=False), flush=True)
    with open(str(_repo / "code/artifacts/experiments/legacy-replay/results/stratified.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

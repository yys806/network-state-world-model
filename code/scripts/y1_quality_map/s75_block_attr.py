# -*- coding: utf-8 -*-
"""S7.5（2.0.5）：质量表分块归因——D vs VRD 的差值为什么在 320–399 段反号。

只用已落盘的逐帧产物（results/s74/），不跑模型。
输出：每 20 帧块的 AP/TP/FP/GT/拓扑，差值与该块协变量的相关。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "d", str(_repo / "code/scripts/y1_quality_map/s74_offline_diag.py"))
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)

NPZ = str(_repo / "code/artifacts/experiments/legacy-replay/results/s74/two_arms_frames.npz")
ARMS = ("D_f32", "VRD_f32")


def main():
    z = np.load(NPZ, allow_pickle=True)
    n = len(z["D_f32_preds"])
    topo = np.asarray(z["D_f32_topo"])  # [idx,nv,nr,nd,rl]
    rec = {a: [] for a in ARMS}
    gts = {a: [] for a in ARMS}
    for i in range(n):
        for a in ARMS:
            g = np.asarray(z[f"{a}_gt"][i])
            gts[a].append(len(g))
            rec[a].append(d.frame_tp_fp(z[f"{a}_preds"][i], z[f"{a}_scores"][i], g, 0.5))

    def ap(a, idxs):
        tps = [t for i in idxs for t in rec[a][i][0]]
        fps = [f for i in idxs for f in rec[a][i][1]]
        return (100 * d.ap_of(tps, fps, sum(gts[a][i] for i in idxs)),
                len(tps), int(sum(tps)), int(sum(fps)))

    rows = []
    for b in range(10):
        idxs = list(range(b * 20, (b + 1) * 20))
        ad, ndetd, tpd, fpd = ap("D_f32", idxs)
        av, ndetv, tpv, fpv = ap("VRD_f32", idxs)
        sub = topo[idxs]
        rows.append({
            "block": b, "frames": [int(topo[idxs[0], 0]), int(topo[idxs[-1], 0])],
            "AP_D": round(ad, 3), "AP_VRD": round(av, 3), "delta": round(ad - av, 3),
            "GT": int(sum(gts["D_f32"][i] for i in idxs)),
            "nDet_D": ndetd, "TP_D": tpd, "FP_D": fpd, "nDet_VRD": ndetv, "TP_VRD": tpv, "FP_VRD": fpv,
            "mean_nv": round(float(sub[:, 1].mean()), 2),
            "mean_nr": round(float(sub[:, 2].mean()), 2),
            "mean_nd": round(float(sub[:, 3].mean()), 2),
            "mean_rl": round(float(sub[:, 4].mean()), 2),
            "GT_per_frame": round(float(np.mean([gts["D_f32"][i] for i in idxs])), 2),
        })
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))

    delta = np.array([r["delta"] for r in rows])
    print("\n块差值:", np.round(delta, 2).tolist(), "mean %.2f" % delta.mean())
    for k in ("GT_per_frame", "mean_nd", "mean_nv", "mean_nr", "mean_rl", "nDet_VRD", "nDet_D", "TP_VRD"):
        v = np.array([r[k] for r in rows], dtype=float)
        if v.std() > 0:
            c = float(np.corrcoef(v, delta)[0, 1])
            print(f"corr(delta, {k}) = {c:+.2f}")

    # 前半 vs 后半（按块）
    first = [r for r in rows if r["block"] <= 5]
    last = [r for r in rows if r["block"] >= 6]
    print("\n前 6 块: delta %.2f, GT/帧 %.2f, nd %.2f" % (
        np.mean([r["delta"] for r in first]), np.mean([r["GT_per_frame"] for r in first]),
        np.mean([r["mean_nd"] for r in first])))
    print("后 4 块: delta %.2f, GT/帧 %.2f, nd %.2f" % (
        np.mean([r["delta"] for r in last]), np.mean([r["GT_per_frame"] for r in last]),
        np.mean([r["mean_nd"] for r in last])))

    with open(str(_repo / "code/artifacts/experiments/legacy-replay/results/s74/block_attr.json"), "w", encoding="utf-8") as f:
        json.dump({"blocks": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

"""在云机上用 opencood 自己的 AP 函数做 purged 8 折块稳定性（P1-b）。

输入：build3.npz（800 帧 × 2 臂的逐帧 pred/score/gt）
输出：每块 AP、Δ、跨块统计；并做 50/100/200 块长敏感性。
"""
import glob
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
from opencood.utils import eval_utils  # noqa: E402

TH = 0.5
CAND = ["/home/ubuntu/ckpt/pijwm_s3P_build3.npz",
        "/home/ubuntu/pijwm_s3P_build3.npz",
        "/home/ubuntu/results/pijwm_s3P_build3.npz"]


def new_stats():
    return {t: {"tp": [], "fp": [], "gt": 0, "score": []} for t in (0.3, 0.5, 0.7)}


def find_npz():
    for p in CAND:
        if glob.glob(p):
            return p
    hits = glob.glob("/home/ubuntu/**/pijwm_s3P_build3.npz", recursive=True)
    return hits[0] if hits else None


def ap_of(frames_stats):
    agg = new_stats()
    for st in frames_stats:
        for t in (0.3, 0.5, 0.7):
            agg[t]["tp"].extend(st[t]["tp"])
            agg[t]["fp"].extend(st[t]["fp"])
            agg[t]["score"].extend(st[t]["score"])
            agg[t]["gt"] += st[t]["gt"]
    r = eval_utils.calculate_ap(agg, TH)
    r = r[0] if isinstance(r, (tuple, list)) else r
    return float(r) * 100


def main():
    p = find_npz()
    if not p:
        print("找不到 build3.npz")
        return 1
    print("用", p, flush=True)
    z = np.load(p, allow_pickle=True)
    arms = sorted({k.split("|")[0] for k in z.keys()})
    frames = sorted({int(k.split("|")[1]) for k in z.keys()})
    print(f"帧 {len(frames)}，臂 {arms}", flush=True)

    per = {}
    for a in arms:
        lst = {}
        for i in frames:
            st = new_stats()
            pb = np.asarray(z[f"{a}|{i}|pred"], dtype=np.float32)
            sb = np.asarray(z[f"{a}|{i}|score"], dtype=np.float32).ravel()
            gb = np.asarray(z[f"{a}|{i}|gt"], dtype=np.float32)
            if pb.ndim != 3:
                pb = np.zeros((0, 8, 3), np.float32)
            if gb.ndim != 3:
                gb = np.zeros((0, 8, 3), np.float32)
            eval_utils.caluclate_tp_fp(torch.as_tensor(pb), torch.as_tensor(sb),
                                       torch.as_tensor(gb), st, TH)
            lst[i] = st
        per[a] = lst

    total = {a: ap_of([per[a][i] for i in frames]) for a in arms}
    print("全 800 帧：" + "  ".join(f"{a}={total[a]:.2f}" for a in arms), flush=True)

    for block in (50, 100, 200):
        print(f"\n=== 块长 {block} 帧（embargo 20 帧）", flush=True)
        rows = []
        for s in range(0, len(frames) - block + 1, block):
            seg = frames[s:s + block]
            seg = [i for i in seg if i - seg[0] >= 20 or i == seg[0]]  # 段首不切内部
            vals = {a: ap_of([per[a][i] for i in seg]) for a in arms}
            d = vals[arms[1]] - vals[arms[0]]
            rows.append((seg[0], seg[-1], vals, d))
            print(f"  [{seg[0]:3d}-{seg[-1]:3d}] " +
                  "  ".join(f"{a}={vals[a]:5.2f}" for a in arms) + f"  Δ={d:+.2f}", flush=True)
        ds = np.array([r[3] for r in rows])
        print(f"  Δ 均值 {ds.mean():+.2f}，标准差 {ds.std(ddof=1):.2f}，"
              f"最小 {ds.min():+.2f}，正号 {int((ds > 0).sum())}/{len(ds)}", flush=True)
    print("BLOCK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

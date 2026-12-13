"""用两份 pkl（0–199、200–399）做数据侧对比：GT 数、GT 距离分布、仅自车预测数。

不依赖点云，只用 pkl 里的 GT 框与 ego_only 的预测框。
"""
import pickle

import numpy as np

FILES = {
    "0-199": "results/s4_age/pijwm_s4v4_main_b200_200f.pkl",
    "200-399": "results/s4_age/pijwm_s4v4_main_b200_200-399_200f.pkl",
}


def centers(gt):
    g = np.asarray(gt, dtype=np.float32).reshape(-1, 8, 3)
    g = g[np.abs(g).sum(axis=(1, 2)) > 1e-6]
    return g.mean(axis=1) if len(g) else np.zeros((0, 3))


for tag, path in FILES.items():
    try:
        rec = pickle.load(open(path, "rb"))
    except FileNotFoundError:
        print(f"{tag}: 文件不在（{path}）")
        continue
    d0 = rec["d0"]
    ego = rec.get("ego_only", [])
    ng, dist, npred = [], [], []
    for (idx, pb, sb, gb) in d0:
        c = centers(gb)
        ng.append(len(c))
        if len(c):
            dist.extend(np.linalg.norm(c[:, :2], axis=1).tolist())
    for (idx, pb, sb, gb) in ego:
        p = np.asarray(pb, dtype=np.float32)
        n = 0 if p.size == 0 or p.ndim != 3 else len(p)
        npred.append(n)
    d = np.array(dist)
    print(f"\n=== {tag}（{len(d0)} 帧）")
    print(f"  GT/帧 均值 {np.mean(ng):.1f}（中位 {np.median(ng):.0f}，最少 {min(ng)}）")
    if len(d):
        print(f"  GT 到自车水平距离 m：中位 {np.median(d):.1f}，"
              f"25% {np.percentile(d, 25):.1f}，75% {np.percentile(d, 75):.1f}，"
              f">50 m 占 {100 * (d > 50).mean():.1f}%")
    if npred:
        print(f"  仅自车预测框/帧 均值 {np.mean(npred):.1f}，"
              f"零框帧数 {sum(1 for x in npred if x == 0)}/{len(npred)}")

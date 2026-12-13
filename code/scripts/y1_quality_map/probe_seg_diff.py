"""两段差异排查 1：纯数据（不跑模型）。

逐帧统计：自车位移/航向变化、GT 帧间位移、无人机点数与 t-1 对 t 的 NN、nv/nr/nd 分布。
"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)


def pose_of(ego):
    p = np.asarray(ego["ego_lidar_pose"], dtype=float).ravel()
    y = np.deg2rad(p[4])
    return p[:2].copy(), y


def nn_dist(a, b, n=250, nb=2500):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    rs = np.random.RandomState(0)
    A = a[rs.choice(len(a), min(n, len(a)), replace=False), :3]
    bb = rs.choice(len(b), min(nb, len(b)), replace=False)
    B = b[bb, :3]
    best = np.full(len(A), 1e9)
    for k in range(0, len(B), 1250):
        C = B[k:k + 1250]
        d = np.sqrt(((A[:, None, :] - C[None, :, :]) ** 2).sum(-1)).min(1)
        best = np.minimum(best, d)
    return float(best.mean())


def gt_centers(ego):
    b = np.asarray(ego["object_bbx_center"], dtype=float).reshape(-1, 7, 3)
    m = np.asarray(ego["object_bbx_mask"]).reshape(-1) > 0
    ids = np.asarray(ego["object_ids"]).reshape(-1)
    b, ids = b[m], ids[m]
    if len(b) == 0:
        return {}, np.zeros((0, 2))
    cen = {int(i): b[k].mean(0)[:2] for k, i in enumerate(ids)}
    return cen, np.stack(list(cen.values()))


def segment(start, n, name):
    ego_d, gt_d, nn_v, nd_list, ncav = [], [], [], [], []
    prev = None
    for idx in range(start, min(800, start + n)):
        cur = ds[idx]["ego"]
        if prev is not None:
            p0, y0 = pose_of(prev)
            p1, y1 = pose_of(cur)
            ego_d.append(float(np.linalg.norm(p1 - p0)))
            g0 = np.asarray(prev["object_bbx_center"], dtype=float).reshape(-1, 3)
            g1 = np.asarray(cur["object_bbx_center"], dtype=float).reshape(-1, 3)
            n0 = int(np.asarray(prev["object_bbx_mask"]).sum())
            n1 = int(np.asarray(cur["object_bbx_mask"]).sum())
            gt_d.append((n0, n1, len(g0), len(g1)))
            a = np.asarray(prev["original_lidar_vis_drone_list"][0], dtype=np.float64)[:, :4]
            b = np.asarray(cur["original_lidar_vis_drone_list"][0], dtype=np.float64)[:, :4]
            nn_v.append(nn_dist(a, b))
        nd_list.append(len(cur["processed_lidar_features_drone_list"]))
        ncav.append((cur["num_veh"], cur["num_rsu"], cur["num_drone"]))
        prev = cur
    ego_d = np.array(ego_d); gt_d = np.array(gt_d); nn_v = np.array(nn_v)
    print(f"\n=== {name}（{start}..{start+n-1}）===")
    print(f"  自车位移/帧 m: mean {ego_d.mean():.3f}  p10 {np.percentile(ego_d,10):.3f}  p90 {np.percentile(ego_d,90):.3f}")
    g0 = np.array([x[0] for x in gt_d]); g1 = np.array([x[1] for x in gt_d])
    print(f"  GT 数量/帧: mean {g0.mean():.1f} → {g1.mean():.1f}")
    print(f"  无人机 t-1 vs t NN m: mean {np.nanmean(nn_v):.3f}  p90 {np.nanpercentile(nn_v,90):.3f}")
    from collections import Counter
    print(f"  拓扑分布: {dict(Counter(ncav))}")


segment(0, 200, "0–199")
segment(200, 200, "200–399")

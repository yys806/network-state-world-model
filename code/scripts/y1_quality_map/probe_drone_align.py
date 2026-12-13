"""诊断：无人机点云在补偿/不补偿下，几何上谁更贴合当帧（NN 距离 + 体素统计）。"""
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
    R = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
    return R, p[:2].copy()


def nn_dist(a, b, n=800):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    rs = np.random.RandomState(0)
    A = a[rs.choice(len(a), min(n, len(a)), replace=False), :3]
    B = b[:, :3]
    best = np.full(len(A), 1e9)
    for k in range(0, len(B), 1500):
        C = B[k:k + 1500]
        d = np.sqrt(((A[:, None, :] - C[None, :, :]) ** 2).sum(-1)).min(1)
        best = np.minimum(best, d)
    return float(best.mean())


for idx in (305, 350, 400):
    cur = ds[idx]["ego"]
    Rt, tt = pose_of(cur)
    cur_pts = np.asarray(cur["original_lidar_vis_drone_list"][0], dtype=np.float64)[:, :4]
    print("=== frame %d: drone points %d ===" % (idx, len(cur_pts)), flush=True)
    for d in (1, 3):
        old = ds[idx - d]["ego"]
        Ro, to = pose_of(old)
        R = Rt.T @ Ro
        t = Rt.T @ (to - tt)
        a = np.asarray(old["original_lidar_vis_drone_list"][0], dtype=np.float64)[:, :4]
        if len(a) == 0:
            print("  d%d: empty" % d, flush=True)
            continue
        p2 = a.copy()
        p2[:, :2] = (R @ p2[:, :2].T).T + t
        v_raw = ds.pre_processor.preprocess(a.astype(np.float32))
        v_cmp = ds.pre_processor.preprocess(p2.astype(np.float32))
        print("  d%d: NN to current  raw %.3f | compensated %.3f m"
              % (d, nn_dist(a, cur_pts), nn_dist(p2, cur_pts)), flush=True)
        print("       voxels raw %d (pts/voxel %.1f) | comp %d (pts/voxel %.1f)"
              % (len(v_raw["voxel_num_points"]), v_raw["voxel_num_points"].mean(),
                 len(v_cmp["voxel_num_points"]), v_cmp["voxel_num_points"].mean()), flush=True)

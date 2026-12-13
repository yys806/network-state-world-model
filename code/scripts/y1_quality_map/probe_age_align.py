"""核验多帧年龄下的补偿是否正确（用静止路侧）。"""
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
    yaw = np.deg2rad(p[4])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return R, p[:2].copy()


def nn_dist(a, b, n=1200):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    idx = np.random.RandomState(0).choice(len(a), min(n, len(a)), replace=False)
    A, B = a[idx, :2], b[:, :2]
    best = np.full(len(A), 1e9)
    for s in range(0, len(B), 2000):
        C = B[s:s + 2000]
        d = np.sqrt(((A[:, None, :] - C[None, :, :]) ** 2).sum(-1)).min(1)
        best = np.minimum(best, d)
    return float(best.mean())


for idx in (305, 350, 400):
    cur = ds[idx]["ego"]
    Rt, tt = pose_of(cur)
    b = np.asarray(cur["original_lidar_vis_rsu_list"][0], dtype=np.float64)[:, :3]
    for d in (1, 2, 3, 5):
        old = ds[idx - d]["ego"]
        Ro, to = pose_of(old)
        R = Rt.T @ Ro
        t = Rt.T @ (to - tt)
        a = np.asarray(old["original_lidar_vis_rsu_list"][0], dtype=np.float64)[:, :3]
        if len(a) == 0 or len(b) == 0:
            print(f"  idx{idx} d{d}: 空")
            continue
        p = a.copy()
        p[:, :2] = (R @ p[:, :2].T).T + t
        print(f"  idx{idx} d{d}: 原样 {nn_dist(a, b):.3f} | 补偿 {nn_dist(p, b):.3f} m "
              f"(点数 {len(a)})")

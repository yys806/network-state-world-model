"""用静止的路侧点云标定位姿约定：哪种平移让 t−1 点云与 t 点云最贴合。"""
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
    yaw = np.deg2rad(p[4]) if p.size >= 6 else 0.0
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return R, p[:2].copy(), np.rad2deg(yaw)


def nn_dist(a, b, n=1500):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    idx = np.random.RandomState(0).choice(len(a), min(n, len(a)), replace=False)
    A = a[idx, :2]
    B = b[:, :2]
    best = np.full(len(A), 1e9)
    for s in range(0, len(B), 2000):
        C = B[s:s + 2000]
        d = np.sqrt(((A[:, None, :] - C[None, :, :]) ** 2).sum(-1)).min(1)
        best = np.minimum(best, d)
    return float(best.mean())


def shift(pts, Rrel, trel):
    p = pts.copy()
    p[:, :2] = (Rrel @ p[:, :2].T).T + trel
    return p


print("=== 坐标系归属：静止 RSU 点云包围盒跨帧是否漂移 ===")
bxs = {}
for idx in (200, 250, 300, 350, 400):
    e = ds[idx]["ego"]
    a = np.asarray(e["original_lidar_vis_rsu_list"][0], dtype=np.float64)[:160, :3]
    if len(a) == 0:
        print(f"  frame {idx}: RSU 空")
        continue
    lo, hi = a.min(0), a.max(0)
    pos = np.asarray(e["ego_lidar_pose"], dtype=float)[:2]
    print(f"  frame {idx}: RSU 点云质心 {np.round(a.mean(0),2)}  bbox {np.round(lo,1)}~{np.round(hi,1)}  ego_xy {np.round(pos,1)}")

for idx in (301, 350, 400):
    t, o = ds[idx]["ego"], ds[idx - 1]["ego"]
    Rt, tt, yawt = pose_of(t)
    Ro, to, yawo = pose_of(o)
    Rrel = Rt.T @ Ro
    d_global = to - tt
    trel = Rt.T @ d_global
    print(f"\nframe {idx}: yaw {yawt:.2f}/{yawo:.2f}  Δglobal={np.round(d_global,2)}  "
          f"t_rel(ego)={np.round(trel,3)}  |Δ|={np.linalg.norm(d_global):.2f} m")

    for name in ("rsu", "drone", "veh"):
        a = np.asarray(o[f"original_lidar_vis_{name}_list"][0], dtype=np.float64)[:, :3]
        b = np.asarray(t[f"original_lidar_vis_{name}_list"][0], dtype=np.float64)[:, :3]
        if len(a) == 0 or len(b) == 0:
            print(f"  {name}: 空")
            continue
        d0 = nn_dist(a, b)
        dp = nn_dist(shift(a, Rrel, trel), b)
        dn = nn_dist(shift(a, Rrel, -trel), b)
        da = nn_dist(shift(a, Rrel, np.array([trel[1], trel[0]])), b)
        sx = shift(a, Rrel, np.array([trel[1], 0.0]))
        sy = shift(a, Rrel, np.array([-trel[1], 0.0]))
        print(f"  {name}: 原样 {d0:.3f} | +t {dp:.3f} | −t {dn:.3f} | 轴交换 {da:.3f} "
              f"| +x {nn_dist(sx, b):.3f} | −x {nn_dist(sy, b):.3f} m")

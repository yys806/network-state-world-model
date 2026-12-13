"""查每源原始点云是否可取、能否复现体素化结果。"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)

it = ds[250]
ego = it["ego"]
print("num_veh/rsu/drone:", ego["num_veh"], ego["num_rsu"], ego["num_drone"])
for t in ("veh", "rsu", "drone"):
    raw = ego.get(f"origin_lidar_{t}")
    vis = ego.get(f"original_lidar_vis_{t}_list")
    plf = ego.get(f"processed_lidar_features_{t}_list")
    print(f"\n{t}: origin_lidar shape={None if raw is None else np.asarray(raw).shape}")
    print(f"  vis_list len={len(vis) if vis is not None else None} "
          f"shapes={[np.asarray(v).shape for v in vis] if vis is not None else None}")
    print(f"  plf len={len(plf)} voxels={[len(x['voxel_num_points']) for x in plf]}")

# 复现性检查：用 origin_lidar_drone 重新体素化，和 plf 里的某一项比
for t in ("drone", "rsu"):
    raw = np.asarray(ego[f"origin_lidar_{t}"], dtype=np.float32)[:, :4]
    out = ds.pre_processor.preprocess(raw)
    n_new = len(out["voxel_num_points"])
    plf = ego.get(f"processed_lidar_features_{t}_list")
    n_old = [len(x["voxel_num_points"]) for x in plf]
    print(f"\n{t}: 重新体素化 {n_new} 体素；原 plf {n_old}")
    if len(plf) == 1:
        same = np.array_equal(np.asarray(out["voxel_coords"]), np.asarray(plf[0]["voxel_coords"]))
        print(f"  voords 完全一致: {same}")
        if not same:
            a = np.asarray(out["voxel_coords"])
            b = np.asarray(plf[0]["voxel_coords"])
            print(f"  形状 {a.shape} vs {b.shape}")

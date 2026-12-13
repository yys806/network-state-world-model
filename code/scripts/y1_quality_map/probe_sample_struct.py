"""检查样本结构：origin_lidar 是否已在自车系、pre_processor 接口、行序稳定性。"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
print("pre_processor:", type(ds.pre_processor).__name__)
print("pre_processor attrs:", [a for a in dir(ds.pre_processor) if not a.startswith("_")][:12])

for idx in (200, 201, 300):
    it = ds[idx]
    ego = it["ego"]
    print(f"\n--- frame {idx} 顶层键 ---")
    print([k for k in ego.keys()])
    for k in ("origin_lidar_drone", "origin_lidar_veh", "origin_lidar_rsu"):
        a = ego.get(k)
        if a is None:
            print(f"  {k}: None")
            continue
        a = np.asarray(a, dtype=float)
        print(f"  {k}: shape={a.shape} x[{a[:,0].min():.1f},{a[:,0].max():.1f}] "
              f"y[{a[:,1].min():.1f},{a[:,1].max():.1f}]")
    plf = ego.get("processed_lidar_features")
    if plf is not None:
        print("  processed_lidar_features:", [tuple(np.asarray(x).shape) for x in plf])
    print("  cav_id:", ego.get("cav_id"))
    print("  spatial_correction_matrix:", np.asarray(ego.get("spatial_correction_matrix")).shape)

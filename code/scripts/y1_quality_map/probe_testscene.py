"""探针：新场景（test/2025_05_05_23_26_24）能不能被现有 config 加载。"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/test_hold"

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = ROOT
print("root:", ROOT, "| max_cav:", cfg.get("heter", {}).get("max_cav"),
      cfg.get("heter", {}).get("max_cav_num"))
ds = build_dataset(cfg, visualize=False, train=False)
print("帧数:", len(ds))

it = ds[0]
ego = it["ego"]
g = np.asarray(ego["object_bbx_center"], dtype=float)
m = np.asarray(ego["object_bbx_mask"]).reshape(-1)
print("GT 有效数:", int((m > 0).sum()))
for s in ("veh", "rsu", "drone"):
    arr = ego.get(f"origin_lidar_{s}")
    n = 0 if arr is None else len(arr)
    print(f"  origin_lidar_{s}: {n} 点")

b = ds.collate_batch_test([it])
print("collate record_len:", b["ego"]["record_len"].tolist() if hasattr(b["ego"]["record_len"], "tolist") else b["ego"]["record_len"])
print("prior_encoding shape:", tuple(b["ego"]["prior_encoding"].shape))

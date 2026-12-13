"""测试「不传无人机」的正确实现：从 list 移除 + 递减 num_drone，而不是塞空体素。"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)
m = train_utils.create_model(cfg).cuda().eval()
sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)

for idx in (300, 301):
    it = ds[idx]
    ego = it["ego"]
    print(f"frame {idx}: num_veh/rsu/drone = {ego['num_veh']}/{ego['num_rsu']}/{ego['num_drone']}")
    # 原始
    b = ds.collate_batch_test([it])
    e = to_dev(b["ego"], torch.device("cuda"))
    with torch.no_grad():
        o = m(e)
    print("  原始 record_len:", int(b["ego"]["record_len"][0]), " OK")
    # 丢无人机：清空 list + num_drone=0 + 重建 merged dict
    it2 = ds[idx]
    it2["ego"]["processed_lidar_features_drone_list"] = []
    it2["ego"]["num_drone"] = 0
    it2["ego"]["merged_lidar_features_dict_drone"] = ds.merge_features_to_dict([])
    try:
        b2 = ds.collate_batch_test([it2])
        e2 = to_dev(b2["ego"], torch.device("cuda"))
        with torch.no_grad():
            o2 = m(e2)
        print("  丢无人机 record_len:", int(b2["ego"]["record_len"][0]), " OK")
    except Exception as ex:
        print("  丢无人机 失败:", type(ex).__name__, str(ex)[:120])

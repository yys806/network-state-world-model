"""查行→源映射：每行特征范数、num_veh/rsu/drone、逐帧是否稳定。"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402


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
BM.install()

for idx in (200, 201, 250, 300, 350):
    it = ds[idx]
    nv, nr, nd = it["ego"]["num_veh"], it["ego"]["num_rsu"], it["ego"]["num_drone"]
    b = ds.collate_batch_test([it])
    ego = to_dev(b["ego"], torch.device("cuda"))
    BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
    with torch.no_grad():
        m(ego)
    f = BM.last_feat()
    norms = [round(float(f[:, r].abs().mean()), 4) for r in range(f.shape[1])]
    print(f"frame {idx} record_len={int(ego['record_len'][0])} veh/rsu/drone={nv}/{nr}/{nd} "
          f"lists={len(it['ego']['processed_lidar_features_veh_list'])}/"
          f"{len(it['ego']['processed_lidar_features_rsu_list'])}/"
          f"{len(it['ego']['processed_lidar_features_drone_list'])}")
    print(f"   row norms: {norms}   ← 0 表示该行空")

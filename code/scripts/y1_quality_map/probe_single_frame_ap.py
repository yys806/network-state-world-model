"""诊断：单帧 AP@0.5 是否本质上退化（不涉及 gateA 的选集逻辑）。

只用 gate0 的 ref 路径：一帧未改动的样本，打印 stats 与 AP。
"""
import sys
sys.path.insert(0, "/home/ubuntu")
sys.path.insert(0, "/home/ubuntu/code")

import torch
from torch.utils.data import DataLoader, Dataset

import gate0_block_v2 as gate0
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils


class OneFrame(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        import os
        return self.base[int(os.environ.get("FRAME", "140"))]


def main() -> int:
    cfg = yu.load_yaml(gate0.CONFIG)
    cfg["root_dir"] = cfg["validate_dir"] = gate0.DATA
    base = build_dataset(cfg, visualize=False, train=False)
    dataset = OneFrame(base)
    dataset.collate_batch_test = base.collate_batch_test
    dataset.post_process = base.post_process
    dataset.pre_processor = base.pre_processor
    dataset.merge_features_to_dict = base.merge_features_to_dict

    model = train_utils.create_model(cfg)
    state = torch.load(gate0.WEIGHTS, map_location="cpu")
    state = state.get("model_state_dict", state)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.cuda().eval()

    sample = dataset[0]
    sample = dataset.collate_batch_test([sample])
    sample["ego"] = gate0.to_device(sample["ego"], torch.device("cuda"))
    with torch.no_grad():
        out = model(sample["ego"])
        result = base.post_process(sample, {"ego": out})
    pred, score, gt = result[0], result[1], result[4]
    print("pred boxes:", 0 if pred is None else len(pred), "gt boxes:", len(gt))

    stats = gate0.new_stats()
    for th in gate0.THRESHOLDS:
        gate0.eval_utils.caluclate_tp_fp(pred, score, gt, stats, th)
        st = stats[th]
        print(f"iou={th} tp={[float(x) for x in st['tp']]} fp={[float(x) for x in st['fp']]} gt={st['gt']}")
    ap, _, _ = gate0.eval_utils.calculate_ap(stats, 0.5)
    print("single-frame AP@0.5 =", ap, "→", 100 * float(ap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
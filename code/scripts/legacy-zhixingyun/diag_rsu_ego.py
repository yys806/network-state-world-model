#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1.6 诊断：RSU 作 ego 时 point_pillar_scatter 崩溃的根因定位。

现象：--stride 50 抽帧时，前 8 帧（对应 idx 0,50,...,350）正常，第 9 帧（idx 400）崩：
  point_pillar_scatter.py:65  pillars = pillar_features[batch_mask, :]
  IndexError: too many indices for tensor of dimension 1

怀疑方向（逐个验证，不预设结论）：
1. 那一帧 RSU 点云为空 → 体素化后 pillars 为空 → pillar_features 退化成 1 维
2. 那一帧 RSU 超通信范围（120 m）被过滤掉 → 源数变化导致 regroup 形状异常
3. 该场景某些帧根本没有 RSU 参与

做法：只做数据侧检查，不跑模型。
"""
import sys

sys.path.insert(0, "/root/code")

import opencood.hypes_yaml.yaml_utils as yu          # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402


def main():
    cfg = yu.load_yaml("/root/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = "/mnt/data/airv2x/train"
    cfg["validate_dir"] = "/mnt/data/airv2x/val"
    cfg["ego_type"] = "rsu"
    ds = build_dataset(cfg, visualize=False, train=False)
    print(f"总帧 {len(ds)}")

    # 先看哪些帧能正常取数据、哪些会炸
    bad = []
    for i in range(0, len(ds), 50):
        try:
            d = ds[i]
            eg = d.get("ego", {})
            # 统计各类型源的 record_len 与点云体素数
            info = {}
            for t in ("vehicle", "rsu", "drone"):
                sub = eg.get(t)
                if isinstance(sub, dict):
                    rl = sub.get("record_len")
                    rl = int(rl.sum()) if rl is not None and hasattr(rl, "sum") else rl
                    info[t] = rl
            vox = eg.get("voxel_features")
            nvox = int(vox.shape[0]) if vox is not None and hasattr(vox, "shape") else None
            print(f"  idx={i:4d} 源数={info} 体素数={nvox}")
        except Exception as e:                          # noqa: BLE001
            bad.append(i)
            print(f"  idx={i:4d} ❌ 取数据失败 {type(e).__name__}: {str(e)[:100]}")

    print(f"\n失败帧：{bad}")


if __name__ == "__main__":
    main()
"""检查：相邻帧无人机列表的顺序是否稳定（是否存在身份错位）。"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
ds = build_dataset(cfg, visualize=False, train=False)


def cents(ego, t):
    lst = ego[f"original_lidar_vis_{t}_list"]
    out = []
    for a in lst:
        a = np.asarray(a, dtype=np.float64)
        out.append(a[:, :2].mean(0) if len(a) else np.array([np.nan, np.nan]))
    return np.array(out)


for seg, start, n in (("dev", 0, 120), ("test", 200, 120)):
    bad = 0
    tot = 0
    maxoff = []
    prev = None
    for idx in range(start, start + n):
        cur = ds[idx]["ego"]
        c1 = cents(cur, "drone")
        if prev is not None:
            c0 = cents(prev, "drone")
            if len(c0) == len(c1) and len(c1) > 1:
                D = np.linalg.norm(c0[:, None, :] - c1[None, :, :], axis=2)
                order = np.argmin(D, axis=1)      # 老的第 i 个最像新的第几个
                tot += 1
                if not np.all(order == np.arange(len(c1))):
                    bad += 1
                    maxoff.append(order.tolist())
        prev = cur
    print(f"{seg}: 两架无人机的帧 {tot} 个，顺序不一致 {bad} 个")
    if maxoff:
        from collections import Counter
        print("   常见错位模式:", Counter(tuple(x) for x in maxoff).most_common(3))

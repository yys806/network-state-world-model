"""P3：查 200–399 段「仅自车 AP=0.00」的成因（数据侧，不跑模型）。

对每帧统计：
  - GT 框数量
  - 每个 GT 框中心到自车的距离
  - 每个 GT 框内的自车点数（3D 框内计数）
若框内点数≈0 → 自车物理上看不到（遮挡/几何），AP=0 合理；
若点数正常 → 管线或标注问题。

用法：python3 p_p3_egoblind.py [start] [end]
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402


def pts_in_box(pts, box):
    """box: (8,3) 角点；用轴对齐包围盒近似计数（够用于判断可见性）"""
    lo = box.min(axis=0)
    hi = box.max(axis=0)
    m = np.all((pts >= lo) & (pts <= hi), axis=1)
    return int(m.sum())


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 400

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    print(f"数据集 {len(ds)} 帧，检查 {start}–{end - 1}", flush=True)

    tot_gt = tot_in = 0
    rows = []
    for idx in range(start, min(end, len(ds))):
        b = ds.collate_batch_test([ds[idx]])
        ego = b["ego"]
        g = ego["object_bbx_center"][0].numpy()
        m = ego["object_bbx_mask"][0].numpy()
        g = g[m > 0]
        n_gt = len(g)

        # 自车点云（第一个 cav）
        pts = ego["lidar_np"][0][0][:, :3].numpy() if "lidar_np" in ego else None
        n_in = []
        if pts is not None and n_gt:
            for k in range(n_gt):
                c = g[k]
                # 用中心 ± 半长宽高近似 3D 框（数据里是 8 角点，取包围盒）
                lo = c[:3] - np.array([3.0, 3.0, 1.5])
                hi = c[:3] + np.array([3.0, 3.0, 1.5])
                mm = np.all((pts >= lo) & (pts <= hi), axis=1)
                n_in.append(int(mm.sum()))
        tot_gt += n_gt
        tot_in += int(np.sum(np.array(n_in) > 5)) if n_in else 0
        rows.append((idx, n_gt, float(np.mean(n_in)) if n_in else 0.0,
                     int(np.sum(np.array(n_in) > 5)) if n_in else 0))
        if idx % 25 == 0:
            print(f"  frame {idx}: GT={n_gt} 平均框内点={rows[-1][2]:.1f} "
                  f"可见GT={rows[-1][3]}", flush=True)

    arr = np.array([[r[1], r[2], r[3]] for r in rows], dtype=float)
    print(f"\n合计 GT={tot_gt}，其中框内点数>5 的 GT={tot_in} "
          f"（{100.0 * tot_in / max(tot_gt, 1):.1f}%）")
    print(f"每帧平均 GT={arr[:, 0].mean():.1f}，"
          f"平均框内点={arr[:, 1].mean():.1f}，平均可见 GT={arr[:, 2].mean():.1f}")


if __name__ == "__main__":
    main()

"""P3 v2：查 200–399 段「仅自车 AP=0.00」的成因（数据侧，不跑模型）。

对每帧每个 GT 框，统计落在框内的原始点数，分别来自：
  - 车辆源 origin_lidar_veh（含自车）
  - 路侧源 origin_lidar_rsu
  - 无人机源 origin_lidar_drone
判据：若 veh 框内点数≈0 而 drone 有 → 自车确实看不见（遮挡/几何），AP=0 合理。

v1 的错误：假设 collate 后的 batch 里有 lidar_np，实际只有体素特征，
          导致「框内点数」恒为 0 的假结果（干跑时发现）。

用法：python3 p3_ego_blind_v2.py [start] [end]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/code")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

VIS_MIN = 5
SRCS = ("veh", "rsu", "drone")


def count_in(pts, lo, hi):
    if pts is None or len(pts) == 0:
        return 0
    m = np.all((pts[:, :3] >= lo) & (pts[:, :3] <= hi), axis=1)
    return int(m.sum())


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 400

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    print(f"数据集 {len(ds)} 帧，检查 {start}–{end - 1}", flush=True)
    _e = ds[start]["ego"]
    print("  GT 形状:", np.asarray(_e["object_bbx_center"]).shape,
          "mask:", np.asarray(_e["object_bbx_mask"]).shape,
          "点数 veh/rsu/drone:",
          len(_e.get("origin_lidar_veh", [])), len(_e.get("origin_lidar_rsu", [])),
          len(_e.get("origin_lidar_drone", [])), flush=True)

    tot = {s: 0 for s in SRCS}
    tot_gt = 0
    per_frame = []
    for idx in range(start, min(end, len(ds))):
        ego = ds[idx]["ego"]
        g = np.asarray(ego["object_bbx_center"], dtype=float)
        m = np.asarray(ego["object_bbx_mask"]).reshape(-1)
        g = g[m > 0].reshape(-1, g.shape[-1])      # (N,7)=x,y,z,dx,dy,dz,yaw
        clouds = {s: np.asarray(ego.get(f"origin_lidar_{s}", np.zeros((0, 4))), dtype=float)
                  for s in SRCS}

        vis = {s: 0 for s in SRCS}
        for box in g:
            c = box[:3]
            r = float(np.hypot(box[3], box[4]))    # 保守外接半径
            lo = np.array([c[0] - r, c[1] - r, c[2] - abs(box[5])])
            hi = np.array([c[0] + r, c[1] + r, c[2] + abs(box[5])])
            for s in SRCS:
                if count_in(clouds[s], lo, hi) >= VIS_MIN:
                    vis[s] += 1
        tot_gt += len(g)
        for s in SRCS:
            tot[s] += vis[s]
        per_frame.append((idx, len(g), vis["veh"], vis["rsu"], vis["drone"]))
        if idx % 25 == 0:
            print(f"  frame {idx}: GT={len(g)} 可见 veh={vis['veh']} "
                  f"rsu={vis['rsu']} drone={vis['drone']}", flush=True)

    print(f"\n合计 GT={tot_gt}")
    for s in SRCS:
        print(f"  {s:5s} 可见 GT={tot[s]:5d}（{100.0 * tot[s] / max(tot_gt, 1):5.1f}%）")
    arr = np.array([[r[1], r[2], r[3], r[4]] for r in per_frame], dtype=float)
    print(f"每帧：GT 均值 {arr[:, 0].mean():.1f}，veh 可见均值 {arr[:, 1].mean():.2f}，"
          f"rsu {arr[:, 2].mean():.2f}，drone {arr[:, 3].mean():.2f}")
    print(f"自车一帧都没看到任何 GT 的帧数：{int((arr[:, 1] == 0).sum())}/{len(arr)}")


if __name__ == "__main__":
    main()

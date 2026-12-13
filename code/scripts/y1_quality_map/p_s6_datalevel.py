"""S6：类型化行映射 + 点云层时间平移（无插值）。

要点：
 1) 行号是动态紧凑排布：车 0..nv-1，路侧 nv..nv+nr-1，无人机 nv+nr..nv+nr+nd-1。
 2) 延迟在**点云层**实现：取 t−Δ 该源原始点云 → 用位姿变到 t 时刻自车系 → 重新体素化。
 3) 不传：该源体素置空（0 个体素），不是把特征置零。
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
import opencood.utils.eval_utils as eval_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


def pose_of(ego):
    p = np.asarray(ego["ego_lidar_pose"], dtype=float).ravel()
    yaw = np.deg2rad(p[4]) if p.size >= 6 else 0.0
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return {"R": R, "t": p[:2].copy()}


def rel_Rt(pose_t, pose_o):
    """旧自车系 -> 新自车系，再映射到点云坐标系。

    实测（静止路侧标定）：点云 x 轴 = 位姿 -y 轴方向。
    即 t_cloud = [-t_pose_y, -t_pose_x]，旋转部分同理转置。
    """
    R = pose_t["R"].T @ pose_o["R"]
    t = pose_t["R"].T @ (pose_o["t"] - pose_t["t"])
    return R, t


def shift_points(pts, R, t):
    p = pts.copy().astype(np.float32)
    xy = p[:, :3].copy()
    xy[:, :2] = (R @ xy[:, :2].T).T + t
    p[:, :3] = xy
    return p


def type_rows(ego):
    nv, nr, nd = int(ego["num_veh"]), int(ego["num_rsu"]), int(ego["num_drone"])
    return {"veh": list(range(0, nv)),
            "rsu": list(range(nv, nv + nr)),
            "drone": list(range(nv + nr, nv + nr + nd))}


class IdxDS(Dataset):
    def __init__(self, base, idxs):
        self.base, self.idxs = base, list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        idx = self.idxs[i]
        return idx, self.base[idx]


def new_stats():
    return {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}


EMPTY = {"voxel_features": np.zeros((0, 32, 4), dtype=np.float32),
         "voxel_coords": np.zeros((0, 3), dtype=np.float32),
         "voxel_num_points": np.zeros((0,), dtype=np.float32)}


def apply_arm(ds, cur, olds, arm):
    """返回 True 表示真的改动了样本。"""
    """就地修改 cur 的样本；arm = ref / veh_off / rsu_off / drone_off / rsu_d1 / drone_d1"""
    ego = cur["ego"]
    rows = type_rows(ego)
    if arm == "ref":
        return False
    if arm.endswith("_off"):
        t = arm[:-4]
        lst = ego[f"processed_lidar_features_{t}_list"]
        for i in range(len(lst)):
            lst[i] = {k: v.copy() for k, v in EMPTY.items()}
        ego[f"merged_lidar_features_dict_{t}"] = ds.merge_features_to_dict(lst)
        return True
    if arm.startswith("both_d"):
        dd = arm[len("both_d"):]
        apply_arm(ds, cur, olds, "rsu_d" + dd)
        apply_arm(ds, cur, olds, "drone_d" + dd)
        return
    import re as _re
    m = _re.match(r"^(veh|rsu|drone)_d(\d+)(ns)?$", arm)
    if m:
        t, dd, ns = m.group(1), int(m.group(2)), bool(m.group(3))
        old = olds.get(dd)
        if old is None:
            return False
        if int(old["ego"]["num_" + t]) == 0:
            return False
        R, tt = rel_Rt(pose_of(ego), pose_of(old["ego"]))
        raw_old = old["ego"].get(f"original_lidar_vis_{t}_list")
        cur_list = ego[f"processed_lidar_features_{t}_list"]
        n = min(len(raw_old), len(cur_list))
        for i in range(n):
            pts = np.asarray(raw_old[i], dtype=np.float32)[:, :4]
            if len(pts) == 0:
                continue
            if not ns:
                pts = shift_points(pts, R, tt)
            cur_list[i] = ds.pre_processor.preprocess(pts)
        ego[f"merged_lidar_features_dict_{t}"] = ds.merge_features_to_dict(cur_list)
        return True
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--arms", default="ref,rsu_off,drone_off,rsu_d1,drone_d1")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)

    warm = max(0, args.warmup)
    frames = list(range(max(0, args.start - warm), min(800, args.start + args.frames)))
    arms = args.arms.split(",")
    stats = {a: new_stats() for a in arms}
    t0 = time.time()
    applied = {}
    stats_bin = {}          # (arm, bin) -> stats
    TH_TURN = 0.5           # |Δyaw| 度；>=0.5 判为转弯帧
    print(f"# 窗口 {frames[0]}-{frames[-1]}（{len(frames)} 帧） arms={arms}", flush=True)

    loader = DataLoader(IdxDS(ds, frames), batch_size=1, shuffle=False, num_workers=1,
                        collate_fn=lambda b: b[0])
    import copy
    from collections import deque
    hist = deque(maxlen=5)
    for fi, (idx, cur_raw) in enumerate(loader):
        olds = {k: hist[-k] for k in range(1, len(hist) + 1)} if hist else {}
        counting = fi >= warm
        for a in arms:
            cur = copy.deepcopy(cur_raw)
            if apply_arm(ds, cur, olds, a):
                applied[a] = applied.get(a, 0) + 1
            batch = ds.collate_batch_test([cur])
            batch["ego"] = to_dev(batch["ego"], dev)
            with torch.no_grad():
                o = model(batch["ego"])
            res = ds.post_process(batch, {"ego": o})
            gtf = res[4] if len(res) >= 5 else res[3]
            if counting:
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[a], th)
                key_bin = None
                if hist:
                    Rt_ = pose_of(cur_raw["ego"])["R"]
                    Ro_ = pose_of(hist[-1]["ego"])["R"]
                    Rrel_ = Rt_.T @ Ro_
                    dy = abs(np.rad2deg(np.arctan2(Rrel_[1, 0], Rrel_[0, 0])))
                    key_bin = "turn" if dy >= TH_TURN else "straight"
                keys = []
                if key_bin:
                    keys.append(key_bin)
                try:
                    nd_ = int(cur_raw["ego"]["num_drone"])
                    keys.append(f"nd{nd_}")
                except Exception:
                    pass
                for kb in keys:
                    st_bin = stats_bin.setdefault((a, kb), new_stats())
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, st_bin, th)
        hist.append(cur_raw)
        if fi % 5 == 0:
            print(f"[{fi+1}/{len(frames)}] frame {idx} {time.time()-t0:.0f}s", flush=True)

    print("\n=== 分箱 AP@0.5（直行 / 转弯）===", flush=True)
    for a in arms:
        parts = []
        for bk in ("straight", "turn", "nd1", "nd2"):
            stt = stats_bin.get((a, bk))
            if not stt or len(stt[0.5]["tp"]) == 0:
                parts.append(f"{bk}=NA")
                continue
            od = f"/home/ubuntu/ckpt/s6bin/{a}_{bk}"
            os.makedirs(od, exist_ok=True)
            rr = eval_utils.eval_final_results(stt, od)
            parts.append(f"{bk}={float(rr[1])*100:.2f}(n={len(stt[0.5]['tp'])})")
        print(f"  {a:<12} " + "  ".join(parts), flush=True)

    print("\n=== AP@0.5 ===", flush=True)
    for a in arms:
        od = f"/home/ubuntu/ckpt/s6/{a}"
        os.makedirs(od, exist_ok=True)
        if len(stats[a][0.5]["tp"]) == 0:
            print(f"  {a:<12} 无预测", flush=True)
            continue
        r = eval_utils.eval_final_results(stats[a], od)
        print(f"  {a:<12} AP50={float(r[1])*100:.2f}", flush=True)


if __name__ == "__main__":
    main()

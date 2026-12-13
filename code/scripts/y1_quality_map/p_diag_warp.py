"""S4′ 排雷：变换方向 / 行映射 / 对照臂（与 p_s5_grid 同一套 API）。

A. 行→源映射：打印 cav_id / record_len
B. 特征相似度：row5 的 t−1 特征在 no_warp / 当前 T_rel / inv(T_rel) 下与 t 帧自身特征的余弦相似度
C. 4 个臂同窗口 AP：row5_d1（现状）/ row5_d1_nowarp / row5_d1_inv / both_off
"""
import argparse
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
import opencood.utils.eval_utils as eval_utils  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

RES = 0.8
R0, R1 = 4, 6


class IdxDS(Dataset):
    def __init__(self, base, idxs):
        self.base, self.idxs = base, list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        idx = self.idxs[i]
        return idx, self.base[idx]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


def pose_of(ego):
    p = np.asarray(ego["ego_lidar_pose_list"][0], dtype=float).ravel()
    yaw = np.deg2rad(p[5]) if p.size >= 6 else 0.0
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return {"R": R, "t": p[:2].copy(), "yaw": yaw}


def theta_of(pose_t, pose_old, H, W, mode="fwd"):
    Tt, To = np.eye(3), np.eye(3)
    Tt[:2, :2], Tt[:2, 2] = pose_t["R"], pose_t["t"]
    To[:2, :2], To[:2, 2] = pose_old["R"], pose_old["t"]
    Trel = np.linalg.inv(Tt) @ To
    if mode == "id":
        Trel = np.eye(3)
    if mode.startswith("px"):
        # 注意：affine_grid 第 0 行对应 x（W），第 1 行对应 y（H）
        Trel = np.eye(3)
        px = float(mode[2:])          # 以 y（H 方向）像素为单位
        th = np.zeros((2, 3), dtype=np.float32)
        th[0, 0] = th[1, 1] = 1.0
        th[0, 2] = 2.0 * px / W   # x 轴归一化用 W（原写成 H，放大 3.52 倍）
        return torch.from_numpy(th)
    if mode == "inv":
        Trel = np.linalg.inv(Trel)
    R, t = Trel[:2, :2], Trel[:2, 2]
    S = np.diag([W * RES / 2.0, H * RES / 2.0])
    Sinv = np.linalg.inv(S)
    th = np.zeros((2, 3), dtype=np.float32)
    th[:2, :2] = Sinv @ R @ S
    th[:2, 2] = Sinv @ t
    return torch.from_numpy(th)


def warp(rows, theta, dev):
    th = theta.to(device=rows.device, dtype=rows.dtype)
    out = []
    for r in range(rows.shape[1]):
        ch = rows[:, r].permute(0, 3, 1, 2)
        grid = F.affine_grid(th.unsqueeze(0), size=ch.shape, align_corners=False)
        out.append(F.grid_sample(ch, grid, align_corners=False, padding_mode="zeros")
                   .permute(0, 2, 3, 1).unsqueeze(1))
    return torch.cat(out, dim=1)


def compos(feat, override_rows, warped):
    L = feat.shape[1]
    parts = []
    for l in range(L):
        if l in override_rows:
            parts.append(warped[:, l - R0:l - R0 + 1])
        else:
            parts.append(feat[:, l:l + 1, :, :, :-3])
    return torch.cat([torch.cat(parts, dim=1), feat[..., -3:]], dim=-1)


def cos_sim(a, b):
    a = a.reshape(-1, a.shape[-1]).float()
    b = b.reshape(-1, b.shape[-1]).float()
    na, nb = a.norm(dim=1), b.norm(dim=1)
    v = (na > 1e-6) & (nb > 1e-6)
    if v.sum() == 0:
        return float("nan")
    return float(F.cosine_similarity(a[v], b[v], dim=1).mean())


def new_stats():
    return {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--frames", type=int, default=40)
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
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp
    BM.install()

    frames = list(range(args.start, min(800, args.start + args.frames)))
    arms = ["ref", "px0.25", "px0.5", "px1"]
    stats = {a: new_stats() for a in arms}
    feat_buf, pose_buf = {}, {}
    sims = {"nowarp": [], "fwd": [], "inv": []}
    ego_shift = []

    print(f"# 窗口 {frames[0]}-{frames[-1]} ({len(frames)} 帧)", flush=True)
    loader = DataLoader(IdxDS(ds, frames), batch_size=1, shuffle=False, num_workers=2,
                        collate_fn=lambda b: b[0])

    with torch.no_grad():
        for fi, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            rl = int(ego["record_len"][0])
            if fi < 3:
                cid = ego.get("cav_id", None)
                try:
                    cid = cid.tolist()
                except Exception:
                    pass
                print(f"[map] frame {idx} record_len={rl} cav_id={cid}", flush=True)

            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            feat = BM.last_feat().detach()
            H, W = feat.shape[2], feat.shape[3]
            feat_buf[idx] = feat[:, R0:R1, :, :, :-3].clone()
            pose_buf[idx] = pose_of(ego)

            if idx - 1 in feat_buf:
                d = float(np.linalg.norm(pose_buf[idx]["t"] - pose_buf[idx - 1]["t"]))
                dyaw = abs(pose_buf[idx]["yaw"] - pose_buf[idx - 1]["yaw"])
                ego_shift.append((d, np.rad2deg(dyaw)))
                cur = feat[:, 5:6, :, :, :-3]
                old = feat_buf[idx - 1][:, 1:2]
                th_f = theta_of(pose_buf[idx], pose_buf[idx - 1], H, W, "fwd")
                if fi < 2:
                    print(f"[theta] H={H} W={W} t_norm={th_f[0,2].item():.5f},{th_f[1,2].item():.5f}", flush=True)
                th_i = theta_of(pose_buf[idx], pose_buf[idx - 1], H, W, "inv")
                sims["nowarp"].append(cos_sim(old, cur))
                sims["fwd"].append(cos_sim(warp(old, th_f, dev), cur))
                sims["inv"].append(cos_sim(warp(old, th_i, dev), cur))

            for name in arms:
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                if name == "both_off":
                    BM.set_feat_override(compos(feat, (4, 5), torch.zeros_like(feat_buf[idx])))
                elif name == "ref":
                    BM.clear_feat_override()
                elif idx - 1 in feat_buf or name.startswith("px"):
                    old = feat_buf.get(idx - 1, feat_buf[idx])
                    if name == "row5_d1_nowarp":
                        w = old
                    else:
                        mode = {"px0.25": "px0.25", "px0.5": "px0.5", "px1": "px1"}.get(name, "fwd")
                        p_old = pose_buf.get(idx - 1, pose_buf[idx])
                        w = warp(old, theta_of(pose_buf[idx], p_old, H, W, mode), dev)
                    BM.set_feat_override(compos(feat, (5,), w))
                o = model(ego)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                res = ds.post_process(batch, {"ego": o})
                gtf = res[4] if len(res) >= 5 else res[3]
                eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[name], 0.5)
            if fi % 5 == 0:
                print(f"[{fi+1}/{len(frames)}] frame {idx}", flush=True)

    print("\n=== B. ego motion ===", flush=True)
    if ego_shift:
        a = np.array(ego_shift)
        print(f"  shift m: mean {a[:,0].mean():.2f}  max {a[:,0].max():.2f}  p90 {np.percentile(a[:,0],90):.2f}", flush=True)
        print(f"  dyaw deg: mean {a[:,1].mean():.2f}  max {a[:,1].max():.2f}", flush=True)

    print("\n=== C. feature cos-sim (higher better) ===", flush=True)
    for k, v in sims.items():
        v = [x for x in v if x == x]
        if v:
            print(f"  {k:>8}: mean {np.mean(v):.4f}  median {np.median(v):.4f}  n={len(v)}", flush=True)

    print("\n=== D. AP@0.5 (same window) ===", flush=True)
    import os
    for a in arms:
        if len(stats[a][0.5]["tp"]) == 0:
            print(f"  {a:<16} no pred", flush=True)
            continue
        od = f"/home/ubuntu/ckpt/diag/{a}"
        os.makedirs(od, exist_ok=True)
        r = eval_utils.eval_final_results(stats[a], od)
        print(f"  {a:<16} AP50={float(r[1])*100:.2f} AP30={float(r[0])*100:.2f}", flush=True)


if __name__ == "__main__":
    main()

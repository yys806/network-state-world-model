"""warp() 单元测试：合成特征图，量测实际位移，判定坐标语义是否正确。

不依赖数据集；只需 torch。
"""
import numpy as np
import torch
import torch.nn.functional as F

RES = 0.8


def theta_of_cur(pose_t, pose_old, H, W, mode="fwd"):
    Tt, To = np.eye(3), np.eye(3)
    Tt[:2, :2], Tt[:2, 2] = pose_t["R"], pose_t["t"]
    To[:2, :2], To[:2, 2] = pose_old["R"], pose_old["t"]
    Trel = np.linalg.inv(Tt) @ To
    if mode == "inv":
        Trel = np.linalg.inv(Trel)
    R, t = Trel[:2, :2], Trel[:2, 2]
    S = np.diag([W * RES / 2.0, H * RES / 2.0])
    Sinv = np.linalg.inv(S)
    th = np.zeros((2, 3), dtype=np.float32)
    th[:2, :2] = Sinv @ R @ S
    th[:2, 2] = Sinv @ t
    return torch.from_numpy(th)


def warp(rows, theta):
    out = []
    for r in range(rows.shape[1]):
        ch = rows[:, r].permute(0, 3, 1, 2)
        grid = F.affine_grid(theta.unsqueeze(0), size=ch.shape, align_corners=False)
        out.append(F.grid_sample(ch, grid, align_corners=False, padding_mode="zeros")
                   .permute(0, 2, 3, 1).unsqueeze(1))
    return torch.cat(out, dim=1)


def blob(H, W, cy, cx):
    y = torch.arange(H).view(H, 1).float()
    x = torch.arange(W).view(1, W).float()
    g = torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 3.0 ** 2))
    return g.view(1, H, W, 1)


def centroid(t):
    t = t[0, 0, :, :, 0]
    tot = t.sum()
    if tot < 1e-8:
        return None
    H, W = t.shape
    ys = (torch.arange(H).float().view(H, 1) * t).sum() / tot
    xs = (torch.arange(W).float().view(1, W) * t).sum() / tot
    return float(ys), float(xs)


def main():
    H, W = 100, 352
    img = blob(H, W, 50.0, 176.0)
    rows = img.unsqueeze(1)          # (1,1,H,W,1)
    print(f"# 合成图 {H}x{W}，斑点中心 (50.0, 176.0)")
    print(f"# 1 像素 = {2.0/H:.5f} (y_norm)  {2.0/W:.5f} (x_norm)\n")

    # 1) 单位阵
    th = torch.zeros(2, 3); th[0, 0] = 1; th[1, 1] = 1
    c = centroid(warp(rows, th))
    print(f"[单位阵]            中心 {c}  （应≈ (50.0, 176.0)）")

    # 2) 纯平移 +3 像素（y 向下）
    for dpx in (1, 3, 5):
        th = torch.zeros(2, 3); th[0, 0] = 1; th[1, 1] = 1
        th[0, 2] = 2.0 * dpx / H          # y 归一化
        c = centroid(warp(rows, th))
        dy = c[0] - 50.0 if c else float("nan")
        print(f"[theta ty=+{dpx}px]      中心 {c}  实际 Δy={dy:+.2f}px")

    # 3) 真实位姿：自车前移 0.74 m（车体系 +x）
    pose_t = {"R": np.eye(2), "t": np.array([100.0, 200.0])}
    pose_o = {"R": np.eye(2), "t": np.array([100.0 + 0.74, 200.0])}
    th_f = theta_of_cur(pose_t, pose_o, H, W, "fwd")
    th_i = theta_of_cur(pose_t, pose_o, H, W, "inv")
    print(f"\n[位姿 fwd] theta=\n{th_f.numpy()}")
    print(f"[位姿 inv] theta=\n{th_i.numpy()}")
    c0 = centroid(rows)
    cf = centroid(warp(rows, th_f))
    ci = centroid(warp(rows, th_i))
    print(f"  未变换中心 {c0}")
    print(f"  fwd 后中心 {cf}   Δx={cf[1]-c0[1]:+.2f}px")
    print(f"  inv 后中心 {ci}   Δx={ci[1]-c0[1]:+.2f}px")
    print("  期望：物体在旧坐标系 x=100.74，在新坐标系 x=100.0，"
          "即内容应左移 0.74 m = 0.93 像素")

    # 4) 能量守恒检查：warp 后与原始的相对差
    for name, th in (("fwd", th_f), ("inv", th_i)):
        w = warp(rows, th)
        d = (w - rows).abs().sum() / rows.abs().sum()
        print(f"  {name}: 相对 L1 变化 {float(d)*100:.2f}%（越小越接近原图）")


if __name__ == "__main__":
    main()

import os, glob, pickle, json, numpy as np, collections, sys

ROOT = "/home/ubuntu/val/2025_05_06_08_16_50"
ego_id = "1785"
rows = []
dirs = sorted(glob.glob(os.path.join(ROOT, "timestamp_*")))
print("帧目录", len(dirs))

def find_meta(td, aid):
    p = os.path.join(td, f"agent_{aid}", "metadata.pkl")
    return p if os.path.exists(p) else None

for i, td in enumerate(dirs):
    p = find_meta(td, ego_id)
    if p is None:
        # 退化：取任意 agent 的 metadata 看结构
        cands = glob.glob(os.path.join(td, "agent_*", "metadata.pkl"))
        if not cands:
            continue
        p = cands[0]
    try:
        m = pickle.load(open(p, "rb"))
    except Exception:
        continue
    def dig(d, key, depth=0):
        if depth > 3 or not isinstance(d, dict):
            return None
        if key in d:
            return d[key]
        for v in d.values():
            r = dig(v, key, depth + 1)
            if r is not None:
                return r
        return None
    pose = dig(m, "lidar_pose")
    vel = dig(m, "velocity") or dig(m, "speed")
    rows.append(dict(idx=i, pose=pose, vel=vel))

print("读到", len(rows), "条")
if rows and rows[0]["pose"] is not None:
    P = np.array([r["pose"] for r in rows if r["pose"] is not None], dtype=float)
    print("pose 形状", P.shape, "示例", np.round(P[0], 2).tolist())
    xy = P[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    print("\n=== 相邻帧位移（米/帧）===")
    qs = np.percentile(step, [0, 10, 25, 50, 75, 90, 100])
    print("分位 0/10/25/50/75/90/100:", np.round(qs, 4).tolist())
    # 分段统计：每 100 帧
    print("\n段  帧范围        平均位移  最大位移  静止帧占比")
    for s in range(0, len(step), 100):
        seg = step[s:s + 100]
        print(f"{s//100}   {s:4d}-{s+len(seg)-1:4d}   {seg.mean():8.4f}  {seg.max():8.4f}  {(seg<1e-4).mean():8.1%}")
    np.save("/home/ubuntu/ego_step.npy", step)
    json.dump(dict(step=step.tolist(), xy=xy.tolist()), open("/home/ubuntu/ego_traj.json", "w"))
    print("\n已存 /home/ubuntu/ego_traj.json 与 ego_step.npy")
else:
    print("未取到 lidar_pose，打印一个 metadata 的键结构：")
    m = pickle.load(open(p, "rb"))
    print(json.dumps({k: str(type(v)) for k, v in m.items()}, ensure_ascii=False)[:800])

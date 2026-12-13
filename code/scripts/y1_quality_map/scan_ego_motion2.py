import os, glob, pickle, json, numpy as np

ROOT = "/home/ubuntu/val/2025_05_06_08_16_50"
EGO = "001785"
dirs = sorted(glob.glob(os.path.join(ROOT, "timestamp_*")))
pos, spd, kinds = [], [], []
miss = 0
for td in dirs:
    p = os.path.join(td, f"agent_{EGO}", "metadata.pkl")
    if not os.path.exists(p):
        miss += 1
        pos.append([np.nan] * 6); spd.append(np.nan); continue
    m = pickle.load(open(p, "rb"))
    odo = m.get("odometry", {})
    pos.append(odo.get("ego_pos", [np.nan] * 6))
    spd.append(float(odo.get("ego_speed", np.nan)))
    kinds.append(m.get("agent_type"))

P = np.array(pos, dtype=float); S = np.array(spd, dtype=float)
print("帧", len(P), "缺 metadata", miss, "agent_type", set(kinds))
ok = ~np.isnan(P[:, 0])
xy = P[ok][:, :2]
step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
print("=== 相邻帧位移（米/帧）分位 ===")
print(np.round(np.percentile(step, [0, 10, 25, 50, 75, 90, 95, 100]), 4).tolist())
print("=== 每 100 帧 ===")
print("段  帧范围        平均位移  最大位移  静止占比  平均速度")
for s in range(0, len(step), 100):
    seg = step[s:s + 100]; sp = S[ok][1:][s:s + 100]
    print(f"{s//100:2d}  {s:4d}-{s+len(seg)-1:4d}  {seg.mean():8.4f}  {seg.max():8.4f}  {(seg<1e-3).mean():7.1%}  {np.nanmean(sp):8.3f}")
json.dump(dict(step=step.tolist(), speed=S.tolist(), xy=xy.tolist()), open("/home/ubuntu/ego_motion.json", "w"))
print("已存 /home/ubuntu/ego_motion.json")

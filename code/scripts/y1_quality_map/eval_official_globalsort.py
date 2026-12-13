# -*- coding: utf-8 -*-
"""官方 AirV2X 评测：同一批逐帧结果，分别用 global_sort_detections=False/True 算 AP。

对应 2.0.9 的「钉口径」：验证本地全局排序实现与官方 global_sort=True 是否一致。
用法：python eval_official_globalsort.py <npz> [<npz> ...]
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
from opencood.utils import eval_utils_airv2x as EV  # noqa: E402

ARMS = ("D_f32", "VRD_f32")
THS = (0.3, 0.5, 0.7)


def run(npz):
    z = np.load(npz, allow_pickle=True)
    n = len(z["D_f32_preds"])
    out = {"npz": npz, "frames": n, "arms": {}}
    for a in ARMS:
        stat = {t: {"fp": [], "tp": [], "score": [], "gt": 0} for t in THS}
        for i in range(n):
            b = np.asarray(z[f"{a}_preds"][i], dtype=np.float32).reshape(-1, 8, 3)
            s = np.asarray(z[f"{a}_scores"][i], dtype=np.float32).reshape(-1)
            g = np.asarray(z[f"{a}_gt"][i], dtype=np.float32).reshape(-1, 8, 3)
            if len(b) == 0:
                for t in THS:
                    stat[t]["gt"] += len(g)
                continue
            for t in THS:
                EV.caluclate_tp_fp(torch.from_numpy(b), torch.from_numpy(s), torch.from_numpy(g), stat, t)
        res = {}
        for t in THS:
            ap_f, _, _ = EV.calculate_ap(stat, t, False)
            ap_g, _, _ = EV.calculate_ap(stat, t, True)
            res[f"AP{int(t*100)}"] = {"frame_sort": round(float(ap_f) * 100, 3),
                                      "global_sort": round(float(ap_g) * 100, 3)}
        out["arms"][a] = res
    for k in ("AP30", "AP50", "AP70"):
        out[f"delta_{k}"] = {
            "frame_sort": round(out["arms"]["D_f32"][k]["frame_sort"] - out["arms"]["VRD_f32"][k]["frame_sort"], 3),
            "global_sort": round(out["arms"]["D_f32"][k]["global_sort"] - out["arms"]["VRD_f32"][k]["global_sort"], 3),
        }
    return out


if __name__ == "__main__":
    allout = {}
    for p in sys.argv[1:]:
        r = run(p)
        allout[p.split("/")[-2]] = r
        print(json.dumps(r, ensure_ascii=False), flush=True)
    with open("/home/ubuntu/ckpt/official_globalsort.json", "w", encoding="utf-8") as f:
        json.dump(allout, f, ensure_ascii=False, indent=1)

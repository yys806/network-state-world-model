# -*- coding: utf-8 -*-
"""S7.4 A 段：四臂逐行核对（物理 ID / 源类型 / 输入范围 / 特征 / 注意力可见性）。

判据见 record/2.0.4。任一不一致即停。
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
import opencood.utils.airv2x_utils as au  # noqa: E402
import v2xvit_age_v6 as BM  # noqa: E402

_ORIG_K = au.get_smallest_k_indices
_KEEP = []


def _wrap_k(dist_list, k):
    idx, ids = _ORIG_K(dist_list, k)
    _KEEP.append([str(i) for i in ids])
    return idx, ids


au.get_smallest_k_indices = _wrap_k

FRAMES = [200, 250, 300, 350]
BLK = 24


def td(d):
    if torch.is_tensor(d):
        return d.to("cuda")
    if isinstance(d, dict):
        return {k: td(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [td(v) for v in d]
    return d


def pts_of(c):
    for k in ("lidar_np", "origin_lidar"):
        if k in c and c[k] is not None:
            return np.asarray(c[k])[:, :3]
    return np.zeros((0, 3))


def main():
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    model = train_utils.create_model(cfg).to("cuda").eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    BM.install()

    out = {"frames": [], "blk": BLK}
    for idx in FRAMES:
        _KEEP.clear()
        base, _, _ = ds.retrieve_base_data(idx, cur_ego_pos_flag=False)
        ids = list(base.keys())
        types = [base[i].get("agent_type") or ("ego" if base[i].get("ego") else "?") for i in ids]
        raw = ds[idx]
        kept_ids = [i for grp in _KEEP for i in grp]
        basemap = {str(k): v for k, v in base.items()}
        kept_ids = [str(i) for i in kept_ids]
        e = raw["ego"]
        nv, nr, nd = int(e["num_veh"]), int(e["num_rsu"]), int(e["num_drone"])
        batch = ds.collate_batch_test([raw])
        batch["ego"] = td(batch["ego"])
        ego = batch["ego"]
        rl = int(ego["record_len"][0])

        BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
        with torch.no_grad():
            model(ego)
        feat = BM.last_feat().detach()
        L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]

        rows = []
        for r in range(min(L, len(kept_ids))):
            cid = kept_ids[r]
            p = pts_of(basemap[cid])
            rows.append({
                "row": r,
                "id": str(cid),
                "type": basemap[cid].get("agent_type"),
                "ego": bool(basemap[cid].get("ego", False)),
                "n_pts": int(len(p)),
                "bbox_min": np.round(p.min(0), 1).tolist() if len(p) else None,
                "bbox_max": np.round(p.max(0), 1).tolist() if len(p) else None,
                "feat_absmean": round(float(feat[0, r, :, :, :-3].abs().mean()), 4),
            })

        seg = ({"veh": list(range(1, nv))} if nv > 1 else {"veh": []})
        seg["rsu"] = list(range(nv, nv + nr))
        seg["drone"] = list(range(nv + nr, nv + nr + nd))

        arm_rows = {
            "D": [0] + seg["drone"],
            "VD": [0] + seg["veh"] + seg["drone"],
            "RD": [0] + seg["rsu"] + seg["drone"],
            "VRD": [0] + seg["veh"] + seg["rsu"] + seg["drone"],
        }
        vis = {}
        for arm, keep in arm_rows.items():
            km = np.zeros((L, H, W), np.float32)
            for r in keep:
                if r < rl:
                    km[r, :, :] = 1.0
            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to("cuda"))
            with torch.no_grad():
                model(ego)
            mt = BM._STATE.get("mask_tensor")
            if mt is None:
                vis[arm] = None
                continue
            t = mt[0]
            ax = [i for i, s in enumerate(t.shape) if s == L][0]
            dims = tuple(i for i in range(t.dim()) if i != ax)
            vis[arm] = [int(x) for x in t.sum(dim=dims).tolist()]
            BM.clear_blocks()

        out["frames"].append({
            "frame": idx, "kept_ids": kept_ids, "groups": list(_KEEP), "all_ids": [str(i) for i in ids],
            "num_veh": nv, "num_rsu": nr, "num_drone": nd, "record_len": rl,
            "seg": seg, "rows": rows, "arms": arm_rows, "visible": vis,
        })
        print(f"[{idx}] kept={kept_ids} groups={_KEEP} nv/nr/nd={nv}/{nr}/{nd} rl={rl}", flush=True)
        for arm, keep in arm_rows.items():
            print("  ", arm, "keep", keep, "visible", vis[arm], flush=True)

    with open("/home/ubuntu/ckpt/s74/rows.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("WROTE rows.json")


if __name__ == "__main__":
    main()

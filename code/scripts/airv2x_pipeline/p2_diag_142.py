#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 1.4.1 诊断：ORACLE 候选集修正 + τ 对照 + 逐帧 GT/预测数

回答三件事：
  1) ORACLE 为什么低于 TOP9 —— 旧版 oracle 的候选集里根本没有 TOP9/FILL，只跟随机比；
  2) τ=0 与 τ=0.2 的差别是否真实（同一批块、同一预算，只换压缩）；
  3) EGO_ONLY 恒为 0 —— 每帧 GT 是多少、自车预测出几个框。

口径：帧 300–349；20 kB；V2XViT best.pth 冻结；块 24 格。
输出：/home/ubuntu/ckpt/p2_diag_1.4.1.json
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code")
import opencood.hypes_yaml.yaml_utils as yu                       # noqa: E402
from opencood.data_utils.datasets import build_dataset            # noqa: E402
from opencood.tools import train_utils                            # noqa: E402
from opencood.utils import eval_utils                             # noqa: E402
import v2xvit_blockmask_v4 as BM                                  # noqa: E402


class IdxDS(Dataset):
    def __init__(self, ds, idxs):
        self.ds, self.idxs = ds, idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.idxs[i], self.ds[self.idxs[i]]


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, list):
        return [to_dev(v, dev) for v in d]
    return d


def ranked_blocks(x, cells, nb_h, nb_w):
    L, H, W, C = x.shape
    out = []
    for l in range(1, L):
        for bh in range(nb_h):
            for bw in range(nb_w):
                blk = x[l, bh * cells:min(H, (bh + 1) * cells), bw * cells:min(W, (bw + 1) * cells), :]
                if blk.numel():
                    out.append((float(blk.abs().mean()), l, bh, bw, blk))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=",".join(str(i) for i in range(400, 500)))
    ap.add_argument("--budget", type=int, default=20480)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--nrand", type=int, default=4)
    ap.add_argument("--cap", type=int, default=3125)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/ubuntu/ckpt/pijwm_400.json")
    a = ap.parse_args()

    idxs = [int(x) for x in a.frames.split(",")]
    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    arms = ["ALL_RAW", "EGO_ONLY", "TOP9_T0", "TOP9_T02", "FILL_T02", "ORACLE_BEST"]
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)} for p in arms}
    per_frame = []

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=2, pin_memory=True, collate_fn=lambda b: b[0])

    def run(batch, tau_map, keep):
        BM.clear_blocks()
        BM.clear_quant()
        f = BM.last_feat()
        if tau_map is not None:
            BM.set_quant_map(tau_map, bits=8, cells=a.cells)
        if keep is not None:
            kg = torch.from_numpy(keep).repeat_interleave(a.cells, 1).repeat_interleave(a.cells, 2)
            BM.set_blocks(kg[:, :f.shape[2], :f.shape[3]].unsqueeze(0).to(dev))
        out = model(batch["ego"])
        BM.clear_blocks()
        BM.clear_quant()
        return ds.post_process(batch, {"ego": out})

    rng = random.Random(a.seed)
    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            BM.clear_blocks()
            BM.clear_quant()
            model(batch["ego"])
            feat = BM.last_feat()
            x = (feat[..., :-3] if feat.shape[-1] > 3 else feat)[0]
            L, H, W, C = x.shape
            nb_h, nb_w = (H + a.cells - 1) // a.cells, (W + a.cells - 1) // a.cells
            ranked = ranked_blocks(x, a.cells, nb_h, nb_w)
            b0 = {k: float(BM.block_bytes(r[4], tau=0.0)) for k, r in enumerate(ranked)}
            b2 = {k: float(BM.block_bytes(r[4], tau=0.2)) for k, r in enumerate(ranked)}

            def rec(name, res, keep_note):
                gtf = res[4] if len(res) >= 5 else res[3]
                n_pred = int(res[1].shape[0])
                seg = {}
                for th in (0.3, 0.5, 0.7):
                    n0, f0 = len(stats[name][th]["tp"]), len(stats[name][th]["fp"])
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[name], th)
                    assert len(stats[name][th]["tp"]) - n0 == n_pred
                    seg[th] = (n0, len(stats[name][th]["tp"]))
                tp5 = sum(stats[name][0.5]["tp"][seg[0.5][0]:seg[0.5][1]])
                fp5 = sum(stats[name][0.5]["fp"][seg[0.5][0]:seg[0.5][1]])
                per_frame.append({"frame": int(idx), "arm": name, "gt": int(gtf.shape[0]),
                                  "pred": n_pred, "tp50": tp5, "fp50": fp5, **keep_note})
                return tp5 - 1.2 * fp5

            # 空掩码 = 全传
            rec("ALL_RAW", run(batch, None, None), {"bytes": 0})

            km_ego = np.zeros((L, nb_h, nb_w), dtype=bool)
            km_ego[0, :, :] = True
            rec("EGO_ONLY", run(batch, np.zeros((L, nb_h, nb_w), dtype=np.float32), km_ego), {"bytes": 0})

            cands = {}
            for label, tau, sel in (
                ("TOP9_T0", 0.0, ranked[:9]),
                ("TOP9_T02", 0.2, ranked[:9]),
            ):
                km = np.zeros((L, nb_h, nb_w), dtype=bool)
                tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km[0, :, :] = True
                used = 0
                for i, r in enumerate(sel):
                    km[r[1], r[2], r[3]] = True
                    tm[r[1], r[2], r[3]] = tau
                    used += b0[i] if tau == 0.0 else b2[i]
                cands[label] = (tm, km, int(used))
                rec(label, run(batch, tm, km), {"bytes": int(used)})

            # FILL_CAP3125（τ=0.2，单块 ≤cap，装不下跳过直到预算满）
            km = np.zeros((L, nb_h, nb_w), dtype=bool)
            tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
            km[0, :, :] = True
            used = 0
            for i, r in enumerate(ranked):
                if b2[i] > a.cap:
                    continue
                if used + b2[i] > a.budget:
                    continue
                used += b2[i]
                km[r[1], r[2], r[3]] = True
                tm[r[1], r[2], r[3]] = 0.2
            cands["FILL_T02"] = (tm, km, int(used))
            rec("FILL_T02", run(batch, tm, km), {"bytes": int(used)})

            # 随机 4 个子集（同 cap、同预算）
            for k in range(a.nrand):
                order = list(range(len(ranked)))
                rng.shuffle(order)
                km = np.zeros((L, nb_h, nb_w), dtype=bool)
                tm = np.zeros((L, nb_h, nb_w), dtype=np.float32)
                km[0, :, :] = True
                used = 0
                for i in order:
                    if b2[i] > a.cap or used + b2[i] > a.budget:
                        continue
                    used += b2[i]
                    r = ranked[i]
                    km[r[1], r[2], r[3]] = True
                    tm[r[1], r[2], r[3]] = 0.2
                cands[f"RAND{k}"] = (tm, km, int(used))

            # 正确的 oracle：在「TOP9×2 + FILL + 4 随机」里按逐帧代理挑最好
            scores = {}
            for name, (tm, km, used) in cands.items():
                r = run(batch, tm, km)
                gtf = r[4] if len(r) >= 5 else r[3]
                tmp = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
                eval_utils.caluclate_tp_fp(r[0], r[1], gtf, tmp, 0.5)
                tp = sum(tmp[0.5]["tp"])
                fp = sum(tmp[0.5]["fp"])
                scores[name] = (tp - 1.2 * fp, tm, km, used)
            best = max(scores, key=lambda k: scores[k][0])
            _, tm, km, used = scores[best]
            rec("ORACLE_BEST", run(batch, tm, km), {"bytes": int(used), "picked": best})

            print(f"[{step+1}/{len(idxs)}] frame {idx} done {time.time()-t0:.0f}s  oracle->{best}", flush=True)

    report = {}
    for p in arms:
        st = {th: {"tp": list(stats[p][th]["tp"]), "fp": list(stats[p][th]["fp"]),
                   "gt": int(sum(r["gt"] for r in per_frame if r["arm"] == p)),
                   "score": list(stats[p][th]["score"])} for th in (0.3, 0.5, 0.7)}
        sp = f"/home/ubuntu/ckpt/diag141/{p}"
        os.makedirs(sp, exist_ok=True)
        r = eval_utils.eval_final_results(st, sp)
        scale = 1.0 if max(r) > 1.0 else 100.0
        report[p] = {"AP30": round(float(r[0]) * scale, 3), "AP50": round(float(r[1]) * scale, 3),
                     "AP70": round(float(r[2]) * scale, 3),
                     "gt": st[0.5]["gt"],
                     "pred_mean": round(float(np.mean([x["pred"] for x in per_frame if x["arm"] == p])), 1),
                     "bytes_mean": int(np.mean([x.get("bytes", 0) for x in per_frame if x["arm"] == p]))}
        print(f"  {p:12s} AP50={report[p]['AP50']:6.2f} gt={report[p]['gt']} pred/帧={report[p]['pred_mean']}", flush=True)

    json.dump({"frames": idxs, "budget": a.budget, "elapsed": round(time.time() - t0, 1),
               "report": report, "per_frame": per_frame},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"完成 {len(idxs)} 帧 {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()

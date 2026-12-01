#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1.6：ego 门禁 —— RSU 作融合端到底掉多少分？

Gemini 2026-11-28 给的门禁判据：
- 掉幅可控（≤5 点）且 l2 > full 趋势不变 → 正式切 RSU，重跑基线
- 掉幅暴跌（≥15 点）→ 放弃改 RSU，论文写「逻辑边缘节点，实验以主车作物理代理」

做法：同一批帧、同一权重，只把配置的 ego_type 从 vehicle 换成 rsu，各跑 full 与 l2:0.3。
关键前提（GPT 指出）：换了 ego，连「本地恒保留的那份特征」也换了，不只是换坐标，
所以必须重新推理，不能拿旧预测做坐标变换。

⚠️ 官方权重是在 vehicle ego 上验的，RSU ego 从未核实。若 full 暴跌，
说明冻结权重不适用于 RSU 视角，此时不能硬切。

用法：
  python ego_gate.py --ego rsu    --frames 24 --policies full,l2:0.3
  python ego_gate.py --ego vehicle --frames 24 --policies full,l2:0.3
两个结果对比即得掉幅。
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
import opencood.utils.eval_utils as eval_utils        # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402
import v2xvit_blockmask as BM                          # noqa: E402

BLOCK = 12


def to_dev(d, dev):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = to_dev(v, dev)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


def blocks_of(H, W, b):
    return (H + b - 1) // b, (W + b - 1) // b


def build_keep(policy, feat, nb_h, nb_w, rng):
    """只实现 full / ego / l2:<r>，门禁不需要更复杂的策略。"""
    if policy == "full":
        return None
    B, L = feat.shape[0], feat.shape[1]
    H, W = feat.shape[2], feat.shape[3]
    if policy == "ego":
        m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool, device=feat.device)
        m[:, 0] = True
        return m
    kind, ratio = policy.split(":")
    assert kind == "l2", f"门禁只支持 l2，收到 {policy}"
    k = max(1, int(round(nb_h * nb_w * float(ratio))))
    f = feat[..., :256].abs().mean(dim=-1)
    m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool, device=feat.device)
    m[:, 0] = True
    for bi in range(B):
        for li in range(1, L):
            blk = torch.zeros(nb_h, nb_w, device=feat.device)
            for a in range(nb_h):
                for b_ in range(nb_w):
                    sh = slice(a * BLOCK, min((a + 1) * BLOCK, H))
                    sw = slice(b_ * BLOCK, min((b_ + 1) * BLOCK, W))
                    blk[a, b_] = f[bi, li, sh, sw].mean()
            m[bi, li].reshape(-1)[torch.topk(blk.reshape(-1), k).indices] = True
    return m


def expand(m, H, W):
    return m.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)[:, :, :H, :W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--ego", default="rsu", choices=["vehicle", "rsu", "drone"])
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--policies", default="full,l2:0.3")
    ap.add_argument("--stride", type=int, default=0,
                    help=">0 时按等间隔抽帧（覆盖全距离范围，不取前 N 帧）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = yu.load_yaml(args.cfg)
    cfg["ego_type"] = args.ego                      # ← 唯一改动：换融合端类型
    cfg["root_dir"] = "/mnt/data/airv2x/train"
    cfg["validate_dir"] = "/mnt/data/airv2x/val"
    if "vehicle" in cfg and isinstance(cfg.get("vehicle"), dict):
        cfg["vehicle"]["ego_type"] = args.ego       # 有些配置嵌在子项里
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"ego_type={args.ego}  权重：缺失 {len(miss)}，多余 {len(unexp)}", flush=True)
    assert len(miss) == 0 and len(unexp) == 0

    BM.install()
    total = len(ds)
    if args.stride > 0:
        idxs = list(range(0, total, args.stride))[:args.frames]
    else:
        idxs = list(range(min(args.frames, total)))
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    print(f"总帧 {total}，本次 {len(idxs)} 帧（stride={args.stride}），策略 {policies}", flush=True)

    rngs = {p: random.Random((args.seed * 1000003 + abs(hash((p, args.ego)))) & 0xFFFFFFFF)
            for p in policies}
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in policies}
    nbox = {p: 0 for p in policies}
    ok_frames = 0

    t0 = time.time()
    failed = []
    with torch.no_grad():
        for k, i in enumerate(idxs):
            try:
                batch = ds.collate_batch_test([ds[i]])
            except Exception as e:                   # noqa: BLE001
                failed.append((i, f"取数据 {type(e).__name__}"))
                print(f"  第 {i} 帧取数据失败：{type(e).__name__} {str(e)[:80]}", flush=True)
                continue
            batch["ego"] = to_dev(batch["ego"], dev)
            try:
                for p in policies:
                    BM.clear_blocks()
                    keep = None
                    if p != "full":
                        model(batch["ego"])                  # 先拿特征
                        feat = BM.last_feat()
                        BM.clear_blocks()
                        H, W = feat.shape[2], feat.shape[3]
                        nb_h, nb_w = blocks_of(H, W, BLOCK)
                        keep = build_keep(p, feat, nb_h, nb_w, rngs[p])
                        BM.set_blocks(expand(keep, H, W))
                    out = model(batch["ego"])
                    BM.clear_blocks()
                    res = ds.post_process(batch, {"ego": out})
                    if res[0] is not None and len(res[0]) > 0:
                        nbox[p] += len(res[0])
                    gtf = res[4] if len(res) >= 5 else res[3]
                    for th in (0.3, 0.5, 0.7):
                        eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[p], th)
                ok_frames += 1
            except Exception as e:                   # noqa: BLE001
                # 单帧前向失败（实测 RSU 作 ego 时个别帧点云为空会炸）→ 跳过并记录，不中断整批
                BM.clear_blocks()
                failed.append((i, f"{type(e).__name__}: {str(e)[:60]}"))
                print(f"  第 {i} 帧前向失败，跳过：{type(e).__name__} {str(e)[:70]}", flush=True)
                continue
            if (k + 1) % 8 == 0:
                print(f"  {k+1}/{len(idxs)}  成功 {ok_frames} 失败 {len(failed)}"
                      f"  {(time.time()-t0)/(k+1):.2f}s/帧", flush=True)

    el = time.time() - t0
    print(f"\nego_type={args.ego} 完成 {ok_frames}/{len(idxs)} 帧，用时 {el:.0f}s", flush=True)
    report = {"ego_type": args.ego, "frames": ok_frames, "elapsed_s": round(el, 1),
              "failed_frames": failed, "policies": policies, "results": {}}
    for p in policies:
        sp = f"/root/ckpt/egogate_{args.ego}_{p.replace(':', '_')}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        report["results"][p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2],
                                "boxes_per_frame": round(nbox[p] / max(ok_frames, 1), 2)}
        print(f"  {p:<12} AP30/50/70 = {a}   框/帧 {nbox[p]/max(ok_frames,1):.2f}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print(f"落盘 {args.out}", flush=True)


if __name__ == "__main__":
    main()
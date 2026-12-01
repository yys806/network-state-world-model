#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PIJWM 2.1：包级选择评测 v2 —— 多进程预取 + 一次读盘多策略 + 统一预算

相对 v1（eval_v2xvit_blocks.py）改了三处，都是 GPT/Gemini 要求改的：
1. DataLoader 多进程预取：实测 GPU 利用率仅 20%，瓶颈在 CPU 端稀疏体素化；
   一帧数据只读一次，多个策略共用，数据成本被摊薄。
2. 预算口径统一：所有策略对每个远端智能体保留**完全相同**的块数
   k = max(1, round(ratio * total))；rand 改成逐智能体独立抽样
   （v1 里 rand 是所有远端共用一个空间块集合，与 l2 不可比）。
3. 新增 fovrand 基线：只在**非空块**里随机选，检验 l2 的增益是否只是"避开了全零 padding 块"。

每帧流程：先空跑一次（这次结果就是 full），从 BM.last_feat() 拿特征给各策略打分，
再对每个策略设掩码重跑一次完整前向。不手动拆 backbone，避免改坏模型内部逻辑。

策略语法：
  full                  不施加掩码（全信息参照，不是"上界"）
  ego                   只保留 ego（下界锚点）
  rand:<r>:<seed>       远端每个智能体独立随机选 k 块
  fovrand:<r>:<seed>    只在非空块里随机选 k 块
  l2:<r>                按块内特征平均绝对值取 top-k（沿用 v1 打分口径）
  ours:<r>:<tau>        块信息量 × 时效衰减 exp(-dt/tau) × 相对 ego 同格的新颖度

ego（L 维第 0 个）永远全保留：本地接收端，特征不过传输链路。
远端比例 r 对应的总保留比例是 1/7 + 6r/7，两个数都要报。
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/root/code")
sys.path.insert(0, "/root")

import opencood.hypes_yaml.yaml_utils as yu            # noqa: E402
import opencood.utils.eval_utils as eval_utils        # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools.train_utils import create_model    # noqa: E402
import v2xvit_blockmask as BM                          # noqa: E402

BLOCK = 12
EPS = 1e-8


class IdxDS(torch.utils.data.Dataset):
    """包装索引，让 DataLoader 在 worker 里做重活（读盘 + 稀疏体素化）。"""

    def __init__(self, ds, idxs):
        self.ds = ds
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        j = self.idxs[i]
        return j, self.ds[j]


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


def block_stats(feat, nb_h, nb_w, b):
    """返回 (B,L,nb_h,nb_w) 的块打分与块非空占比。

    打分口径与 v1 一致：块内前 256 通道的平均绝对值。
    非空判据：块内存在任一位置、任一通道严格大于 0。
    """
    B, L, H, W, _ = feat.shape
    f = feat[..., :256].abs().mean(dim=-1)
    nz = (feat.abs().sum(dim=-1) > 0).float()
    sc = torch.zeros(B, L, nb_h, nb_w, device=feat.device)
    ok = torch.zeros(B, L, nb_h, nb_w, device=feat.device)
    for bh in range(nb_h):
        for bw in range(nb_w):
            sh = slice(bh * b, min((bh + 1) * b, H))
            sw = slice(bw * b, min((bw + 1) * b, W))
            sc[:, :, bh, bw] = f[:, :, sh, sw].mean(dim=(-2, -1))
            ok[:, :, bh, bw] = nz[:, :, sh, sw].mean(dim=(-2, -1))
    return sc, ok


def build_keep(policy, feat, dt, rng, nb_h, nb_w):
    """返回 (B,L,nb_h,nb_w) 布尔块掩码；None 表示全传。"""
    if policy == "full":
        return None
    B, L = feat.shape[0], feat.shape[1]
    H, W = feat.shape[2], feat.shape[3]
    total = nb_h * nb_w
    if policy == "ego":
        m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool, device=feat.device)
        m[:, 0] = True
        return m
    if policy == "ones":
        # 恒等性检查：全 True 掩码必须与「完全不装掩码」给出同一个 AP
        return torch.ones(B, L, nb_h, nb_w, dtype=torch.bool, device=feat.device)

    parts = policy.split(":")
    kind, ratio = parts[0], float(parts[1])
    k = max(1, int(round(total * ratio)))
    m = torch.zeros(B, L, nb_h, nb_w, dtype=torch.bool, device=feat.device)
    m[:, 0] = True                                   # ego 恒保留
    sc, ok = block_stats(feat, nb_h, nb_w, BLOCK)
    all_ids = [(a, b_) for a in range(nb_h) for b_ in range(nb_w)]

    for bi in range(B):
        if kind == "ours":
            tau = float(parts[2]) if len(parts) > 2 else 1.0
            eg = feat[bi, 0, :, :, :256]
            eg_sq = (eg * eg).sum(dim=-1).sqrt()
        for li in range(1, L):
            if kind == "rand":
                for a, b_ in rng.sample(all_ids, min(k, total)):
                    m[bi, li, a, b_] = True
            elif kind == "fovrand":
                cand = [(int(a), int(b_)) for a, b_ in
                        torch.nonzero(ok[bi, li] > 0, as_tuple=False).tolist()]
                if len(cand) < k:
                    cand = all_ids
                for a, b_ in rng.sample(cand, min(k, len(cand))):
                    m[bi, li, a, b_] = True
            elif kind == "l2":
                flat = sc[bi, li].reshape(-1)
                m[bi, li].reshape(-1)[torch.topk(flat, k).indices] = True
            elif kind == "ours":
                t = float(dt[bi, li]) if dt is not None else 0.0
                fresh = math.exp(-max(0.0, t) / max(tau, 1e-3))
                ag = feat[bi, li, :, :, :256]
                num = (ag * eg).sum(dim=-1)
                den = ag.norm(dim=-1) * eg_sq + EPS
                nov = (1.0 - num / den).clamp(min=0)
                nb = torch.zeros(nb_h, nb_w, device=feat.device)
                for a in range(nb_h):
                    for b_ in range(nb_w):
                        sh = slice(a * BLOCK, min((a + 1) * BLOCK, H))
                        sw = slice(b_ * BLOCK, min((b_ + 1) * BLOCK, W))
                        nb[a, b_] = nov[sh, sw].mean()
                score = (sc[bi, li] * nb * fresh).reshape(-1)
                m[bi, li].reshape(-1)[torch.topk(score, k).indices] = True
            else:
                raise ValueError(f"未知策略 {policy}")
    return m


def expand(m, H, W):
    """(B,L,nb_h,nb_w) → (B,L,H,W)。必须裁到真实 H/W：nb_h*BLOCK 会超出边界。"""
    return m.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)[:, :, :H, :W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="/root/ckpt/v2xvit/config.yaml")
    ap.add_argument("--ckpt", default="/root/ckpt/v2xvit/best.pth")
    ap.add_argument("--policies", default="full")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=0, help=">0 时等间隔抽帧，避免只取前 N 帧的远目标偏差")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump-per-frame", default="", help="落逐帧 TP/FP/score 供配对 bootstrap")
    ap.add_argument("--root", default="/mnt/data/airv2x/train")
    ap.add_argument("--val", default="/mnt/data/airv2x/val")
    args = ap.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    cfg = yu.load_yaml(args.cfg)
    cfg["root_dir"] = args.root
    cfg["validate_dir"] = args.val
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = create_model(cfg).to(dev).eval()
    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"权重：缺失 {len(miss)}，多余 {len(unexp)}", flush=True)
    assert len(miss) == 0 and len(unexp) == 0

    BM.install()
    total_n = len(ds)
    if args.stride > 0:
        idxs = list(range(0, total_n, args.stride))
        if args.frames > 0:
            idxs = idxs[:args.frames]
    else:
        n_req = total_n if args.frames <= 0 else min(args.frames, total_n)
        idxs = list(range(n_req))
    n = len(idxs)
    print(f"总帧数 {total_n}，本次 {n} 帧（stride={args.stride}），workers={args.workers}，策略 {policies}",
          flush=True)

    rngs = {p: random.Random((args.seed * 1000003 + abs(hash(p))) & 0xFFFFFFFF)
            for p in policies}
    stats = {p: {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}
             for p in policies}
    kept = {p: [0, 0] for p in policies}       # [保留块数, 总块数]
    logged = False
    perframe = {p: [] for p in policies}        # 逐帧 tp/fp/score/gt，供配对 bootstrap

    loader = DataLoader(IdxDS(ds, idxs), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        prefetch_factor=2 if args.workers else None,
                        persistent_workers=bool(args.workers),
                        collate_fn=lambda b: b[0])   # 不做默认 batch 拼接：字典里有负步长 numpy

    def run(policy, batch, keep, H=None, W=None):
        BM.clear_blocks()
        if keep is not None:
            BM.set_blocks(expand(keep, H, W))
        out = model(batch["ego"])
        BM.clear_blocks()
        return ds.post_process(batch, {"ego": out})

    def record(pol, res, gt_f):
        """累加全局统计，并落一份逐帧记录（供配对 bootstrap 与 TP/FP 分解）。"""
        rec = {}
        for th in (0.3, 0.5, 0.7):
            st = stats[pol]                          # 评测函数要外层（按阈值分层的）字典
            n_tp0, n_fp0 = len(st[th]["tp"]), len(st[th]["fp"])
            eval_utils.caluclate_tp_fp(res[0], res[1], gt_f, st, th)
            rec[str(th)] = {
                "tp": [int(v) for v in st[th]["tp"][n_tp0:]],
                "fp": [int(v) for v in st[th]["fp"][n_fp0:]],
                "score": [],
                "gt": int(gt_f.shape[0]) if gt_f is not None else 0,
            }
        # 分数不进 stats["score"]（官方实现没往里塞），单独从 res 取
        sc = res[1]
        if sc is not None:
            sc = sc.detach().cpu().numpy() if torch.is_tensor(sc) else sc
            rec_scores = [round(float(x), 6) for x in list(sc)]
            for th in ("0.3", "0.5", "0.7"):
                rec[th]["score"] = rec_scores
        if args.dump_per_frame:
            perframe[pol].append({"frame": int(step), **rec})

    t0 = time.time()
    with torch.no_grad():
        for step, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)

            # 空跑一次拿特征；这次的结果同时就是 full
            res_full = run("full", batch, None)
            feat = BM.last_feat()
            assert feat is not None, "没拿到特征，掩码策略无法打分"
            H, W = feat.shape[2], feat.shape[3]
            nb_h, nb_w = blocks_of(H, W, BLOCK)
            if not logged:
                _, ok = block_stats(feat, nb_h, nb_w, BLOCK)
                print(f"[诊断] 第 0 帧全零块占比 {(1 - float(ok.mean())) * 100:.1f}%"
                      f"  (块网格 {nb_h}x{nb_w}={nb_h * nb_w})", flush=True)
                logged = True

            if "full" in policies:
                gtf = res_full[4] if len(res_full) >= 5 else res_full[3]
                record("full", res_full, gtf)
                tot = int(feat.shape[1] * nb_h * nb_w)
                kept["full"][0] += tot
                kept["full"][1] += tot

            dt = batch["ego"]["prior_encoding"][..., 1].reshape(feat.shape[0], -1) \
                if batch["ego"]["prior_encoding"].shape[-1] >= 2 else None

            for p in policies:
                if p == "full":
                    continue
                keep = build_keep(p, feat, dt, rngs[p], nb_h, nb_w)
                res = run(p, batch, keep, H, W)
                gtf = res[4] if len(res) >= 5 else res[3]
                record(p, res, gtf)
                kept[p][0] += int(keep.sum().item())
                kept[p][1] += int(keep.numel())

            if (step + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {step + 1}/{n}  {el / (step + 1):.2f}s/帧（{len(policies)} 策略）"
                      f"  剩余约 {(n - step - 1) * el / (step + 1) / 60:.1f} 分钟", flush=True)

    el = time.time() - t0
    print(f"\n完成 {n} 帧，用时 {el:.0f}s（{el / n:.2f}s/帧，{len(policies)} 策略）", flush=True)

    # 必须在 eval_final_results 之前落盘：它会原地累加 fp/tp，落完再算会污染逐帧记录
    if args.dump_per_frame:
        with open(args.dump_per_frame, "w") as f:
            json.dump({"frames": n, "policies": policies, "per_frame": perframe},
                      f, ensure_ascii=False)
        print(f"逐帧记录落盘 {args.dump_per_frame}", flush=True)

    report = {}
    for p in policies:
        sp = f"/root/ckpt/evalv2_{p.replace(':', '_')}"
        os.makedirs(sp, exist_ok=True)
        res = eval_utils.eval_final_results(stats[p], sp)
        vals = list(res) if isinstance(res, (tuple, list)) else [res]
        aps = [v for v in vals if isinstance(v, (int, float))]
        a = (aps[0], aps[3], aps[6]) if len(aps) >= 9 else (aps[0], aps[1], aps[2])
        scale = 1.0 if max(a) > 1.0 else 100.0
        a = tuple(round(x * scale, 4) for x in a)
        kr = kept[p][0] / max(1, kept[p][1])
        report[p] = {"AP30": a[0], "AP50": a[1], "AP70": a[2], "keep_ratio": round(kr, 4)}
        print(f"  {p:22s} AP30/50/70 = {a}   保留块 {kr * 100:.1f}%", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"frames": n, "elapsed_s": round(el, 1), "workers": args.workers,
                       "seed": args.seed, "policies": policies, "results": report},
                      f, indent=1, ensure_ascii=False)
        print(f"落盘 {args.out}", flush=True)


if __name__ == "__main__":
    main()

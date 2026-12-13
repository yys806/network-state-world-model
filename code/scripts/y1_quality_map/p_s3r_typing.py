"""S7.0/S7.1：按源类型重建质量映射表（类型子集 × 每源配额 k）。

配置：∅ + {V,R,D,VR,VD,RD,VRD} × k∈{75,50,25} = 22 个/段；另加真·全传 F32 参照。

语义锁死：
 1) 按块内 |feat| 均值降序取前 k 块（每源上限 75）；
 2) τ 只在 block_bytes 内截断，不参与排序；
 3) 字节 = 截断 + bits + zlib + 8B 头；自车行不计；
 4) 真·全传 = VRD / k=75 / τ=0 / bits=32。
"""
import argparse
import hashlib
import json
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
import v2xvit_age_v6 as BM  # noqa: E402

TAU = 0.05
BITS = 8
BLK = 24
K_LIST = (75, 50, 25)
SUBSETS = ("∅", "V", "R", "D", "VR", "VD", "RD", "VRD")


def to_dev(d, dev):
    if torch.is_tensor(d):
        return d.to(dev, non_blocking=True)
    if isinstance(d, dict):
        return {k: to_dev(v, dev) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_dev(v, dev) for v in d]
    return d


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


def type_rows(ego):
    """返回 {类型: [行号...]}，自车不在任何类型里。"""
    nv, nr, nd = int(ego["num_veh"]), int(ego["num_rsu"]), int(ego["num_drone"])
    V = list(range(1, nv))                       # 行 0 是自车，V 不含自车
    R = list(range(nv, nv + nr))
    D = list(range(nv + nr, nv + nr + nd))
    return {"V": V, "R": R, "D": D}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--k", default="75,50,25")
    ap.add_argument("--subsets", default="∅,V,R,D,VR,VD,RD,VRD")
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ks = [int(x) for x in args.k.split(",")]
    subs = [s for s in args.subsets.split(",") if s]
    arms = []
    for s in subs:
        if s == "∅":
            arms.append(("∅", 0))
        else:
            for k in ks:
                arms.append((s, k))
    arms.append(("F32", 75))          # 真·全传参照

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k7[7:] if k7.startswith("module.") else k7): v for k7, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    BM.install()

    frames = list(range(args.start, min(800, args.start + args.frames)))
    stats = {a: new_stats() for a in arms}
    byt = {a: 0.0 for a in arms}
    blk = {a: 0 for a in arms}
    src = {a: 0 for a in arms}
    rec = {a: [] for a in arms}

    print(f"# 窗口 {frames[0]}-{frames[-1]} ({len(frames)} 帧) 臂数 {len(arms)}", flush=True)
    loader = DataLoader(IdxDS(ds, frames), batch_size=1, shuffle=False, num_workers=2,
                        collate_fn=lambda b: b[0])
    t0 = time.time()

    with torch.no_grad():
        for fi, (idx, raw) in enumerate(loader):
            batch = ds.collate_batch_test([raw])
            batch["ego"] = to_dev(batch["ego"], dev)
            ego = batch["ego"]
            rl = int(ego["record_len"][0])
            tr = type_rows(raw["ego"])

            BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
            model(ego)
            feat = BM.last_feat().detach()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]
            nb_h, nb_w = (H + BLK - 1) // BLK, (W + BLK - 1) // BLK

            # 每行每块的均值，先算一次
            means = {}
            for r in range(L):
                xf = feat[0, r, :, :, :-3]
                arr = []
                for bh in range(nb_h):
                    for bw in range(nb_w):
                        t_ = xf[bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK), :]
                        if t_.numel():
                            arr.append((float(t_.abs().mean()), bh, bw, t_))
                arr.sort(key=lambda x: -x[0])
                means[r] = arr

            for (s, k) in arms:
                rows = []
                if s != "∅":
                    for t in s:
                        rows += tr.get(t, [])
                rows = [r for r in rows if r < rl]
                km = np.zeros((L, H, W), dtype=np.float32)
                km[0, :, :] = 1.0        # 自车行恒全传（不计字节）
                used, cnt, nsrc = 0, 0, 0
                use_f32 = (s == "F32")
                kk = 75 if use_f32 else k
                tau_ = 0.0 if use_f32 else TAU
                bits_ = 32 if use_f32 else BITS
                for r in rows:
                    taken = 0
                    for e, bh, bw, t_ in means[r][:kk]:
                        km[r, bh * BLK:min(H, (bh + 1) * BLK), bw * BLK:min(W, (bw + 1) * BLK)] = 1.0
                        if not use_f32:
                            used += int(BM.block_bytes(t_, tau=tau_, bits=bits_))
                        taken += 1
                    cnt += taken
                    nsrc += 1
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                if not use_f32:
                    BM.set_quant(tau=TAU, bits=BITS)
                    BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
                o = model(ego)
                BM.clear_blocks(); BM.clear_quant(); BM.clear_feat_override()
                res = ds.post_process(batch, {"ego": o})
                gtf = res[4] if len(res) >= 5 else res[3]
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(res[0], res[1], gtf, stats[(s, k)], th)
                byt[(s, k)] += used
                blk[(s, k)] += cnt
                src[(s, k)] += nsrc
                rec[(s, k)].append(idx)
            if fi % 10 == 0:
                print(f"[{fi+1}/{len(frames)}] frame {idx} {time.time()-t0:.0f}s", flush=True)

    rep = {}
    for a in arms:
        od = f"/home/ubuntu/ckpt/s3r/{args.tag}_{a[0]}_{a[1]}"
        os.makedirs(od, exist_ok=True)
        r = eval_utils.eval_final_results(stats[a], od)
        rep[f"{a[0]}@k{a[1]}"] = {
            "AP30": round(float(r[0]) * 100, 3),
            "AP50": round(float(r[1]) * 100, 3),
            "kB_per_frame": round(byt[a] / len(frames) / 1e3, 1),
            "blocks_per_frame": round(blk[a] / len(frames), 1),
            "sources_per_frame": round(src[a] / len(frames), 2),
        }
    out = {"tag": args.tag, "start": args.start, "frames": len(frames),
           "tau": TAU, "bits": BITS, "block": BLK, "arms": rep}
    body = json.dumps(out, ensure_ascii=False, sort_keys=True)
    h = hashlib.md5(body.encode()).hexdigest()[:8]
    path = f"/home/ubuntu/ckpt/s3r_{args.tag}_{args.start}_{len(frames)}f_{h}.json"
    if os.path.exists(path):
        print("已存在，拒跑:", path, flush=True)
        sys.exit(1)
    open(path, "w", encoding="utf-8").write(body)
    print("\n=== 汇总 ===", flush=True)
    for kk in sorted(rep, key=lambda x: -rep[x]["AP50"]):
        v = rep[kk]
        print(f"  {kk:<10} AP50={v['AP50']:6.2f}  kB/帧={v['kB_per_frame']:7.1f}  "
              f"块={v['blocks_per_frame']:6.1f}  源={v['sources_per_frame']:4.2f}", flush=True)
    print("结果:", path, flush=True)


if __name__ == "__main__":
    main()

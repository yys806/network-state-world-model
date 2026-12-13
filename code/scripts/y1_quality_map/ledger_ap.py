# -*- coding: utf-8 -*-
"""1.1.6 D2 收尾：账本 -> 真实检测 -> 出 AP

两臂：FULL（全块可用） vs LEDGER（8 子时隙、20 kB、含遮挡，只保留真正到手的块）
"""
import argparse, pickle, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
import v2xvit_blockmask_v4 as BM
from ledger_stub import Token, DeliveryLedger, ChannelStub

CKPT = "/home/ubuntu/ckpt/v2xvit/best.pth"
CELLS = 24


class IdxDS(Dataset):
    def __init__(self, ds, idxs): self.ds, self.idxs = ds, idxs
    def __len__(self): return len(self.idxs)
    def __getitem__(self, i): return self.idxs[i]


def split_blocks(feat, cells=CELLS):
    B, L, H, W, C = feat.shape
    ph = (cells - H % cells) % cells
    pw = (cells - W % cells) % cells
    x = torch.nn.functional.pad(feat, (0, 0, 0, pw, 0, ph))
    nbh, nbw = (H + ph) // cells, (W + pw) // cells
    return x.view(B, L, nbh, cells, nbw, cells, C).permute(0, 1, 2, 4, 3, 5, 6), nbh, nbw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="400:419")
    ap.add_argument("--budget", type=int, default=20480)
    ap.add_argument("--cap", type=int, default=25000)
    ap.add_argument("--blocked", default="3,6")
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--out", default="/home/ubuntu/ledger_ap.pkl")
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.frames.split(":")]
    blocked = [int(x) for x in args.blocked.split(",") if x != ""]

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    model = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load(CKPT, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (len(miss), len(unexp))
    BM.install()
    post = ds.post_processor
    frames = list(range(lo, hi + 1))
    BM.set_quant_map(np.full((7, 5, 15), args.tau, dtype=np.float32), bits=8, cells=CELLS, skip_ego=True)

    raws, stats = [], []
    t0 = time.time()
    for bi, idx in enumerate(frames):
        batch = ds.collate_batch_test([ds[idx]])
        batch["ego"] = train_utils.to_device(batch["ego"], dev)
        with torch.no_grad():
            out_full = model(batch["ego"])
            feat = BM.last_feat()
        blk, nbh, nbw = split_blocks(feat)
        B, L = feat.shape[0], feat.shape[1]
        core = blk[..., :-3] if blk.shape[-1] > 3 else blk   # 末尾 3 通道是 prior_encoding（时间延迟/x/y），不算载荷
        sizes = np.zeros((L, nbh, nbw), dtype=np.int64)
        for l in range(L):
            for i in range(nbh):
                for j in range(nbw):
                    sizes[l, i, j] = BM.block_bytes(core[0, l, i, j], tau=args.tau, header_bytes=8, bits=8)
        energy = core[0].float().pow(2).sum(dim=(3, 4, 5)).sqrt().cpu().numpy()   # (L,nbh,nbw)
        flat = [(l, i, j, int(sizes[l, i, j])) for l in range(1, L) for i in range(nbh) for j in range(nbw)]
        flat.sort(key=lambda t: -float(energy[t[0], t[1], t[2]]))              # 能量降序
        toks = [Token(tid=k, nbytes=s) for k, (_, _, _, s) in enumerate(flat)]
        led = DeliveryLedger(toks, budget_bytes=args.budget, slots=8,
                             channel=ChannelStub(capacity_bits=args.cap, blocked_slots=blocked))
        # 策略：能量降序；本槽装不完的跳过（这是策略决定，不是账本决定）
        def policy(slot, st):
            cap = led.channel.capacity(slot)
            cap = min(cap, led.budget_bytes * 8 - led.used_bits)
            out, acc = [], 0
            for t in toks:
                if t.done or t.remaining == 0:
                    continue
                if t.remaining <= cap - acc:
                    out.append(t.tid); acc += t.remaining
                if acc >= cap:
                    break
            return out
        res = led.run(policy)
        keep_blk = torch.zeros((L, nbh, nbw), dtype=torch.float32)
        keep_blk[0, :, :] = 1.0      # 自车不传、本地全量保留（设计口径 skip_ego）
        for k in res.delivered:
            l, i, j, _ = flat[k]
            keep_blk[l, i, j] = 1.0
        Hf, Wf = feat.shape[2], feat.shape[3]
        kg = keep_blk.repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
        kg = kg[:, :Hf, :Wf].unsqueeze(0).to(dev)
        with torch.no_grad():
            BM.set_blocks(kg)
            out_led = model(batch["ego"])
            BM.clear_blocks()
        # EGO-ONLY：协同方全掩掉，只剩自车（0 B 基线）
        ego_only = torch.zeros((L, nbh, nbw), dtype=torch.float32)
        ego_only[0, :, :] = 1.0
        kg_ego = ego_only.repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)[:, :Hf, :Wf].unsqueeze(0).to(dev)
        with torch.no_grad():
            BM.set_blocks(kg_ego)
            out_ego = model(batch["ego"])
            BM.clear_blocks()
        for arm, out in (("FULL", out_full), ("LEDGER", out_led), ("EGO_ONLY", out_ego)):
            pc = ds.post_process(batch, {"ego": out})
            np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
            raws.append(dict(frame=idx, arm=arm,
                             box=np_of(pc[0]), score=np_of(pc[1]), gt=np_of(pc[4])))
        n_collab = (L - 1) * nbh * nbw
        arrived_real = sum(1 for k in res.delivered if flat[k][3] > 8)
        n_cont = sum(1 for s in res.per_slot for (tid, bits) in s["tokens"] if bits < 0)
        stats.append(dict(frame=idx, blocks=n_collab, arrived=arrived_real, arrived_all=len(res.delivered),
                          used_bytes=res.used_bytes, wasted=res.wasted_bits,
                          wasted_bytes=(res.wasted_bits + 7) // 8,
                          partial=len(res.partial), sent=res.sent_bits))
        if bi % 5 == 0:
            print(f"  {bi+1}/{hi-lo+1} 帧{idx} 协同块{stats[-1]['blocks']} 非空到手{stats[-1]['arrived']} "
                  f"用{stats[-1]['used_bytes']}B {(time.time()-t0)/(bi+1):.1f}s/帧", flush=True)

    pickle.dump(raws, open(args.out, "wb"))
    a = np.array([s["arrived"] for s in stats]); b = np.array([s["blocks"] for s in stats])
    u = np.array([s["used_bytes"] for s in stats])
    w = np.array([s["wasted_bytes"] for s in stats]); pt = np.array([s["partial"] for s in stats])
    print(f"\n完成 {len(stats)} 帧：平均到手 {a.mean():.1f}/{b.mean():.0f} 块（{100*a.mean()/b.mean():.1f}%），"
          f"平均用 {u.mean():.0f} B，平均浪费 {w.mean():.0f} B，平均半截块 {pt.mean():.1f}，{(time.time()-t0)/60:.1f} 分钟")
    print(f"预算触顶帧数：{int((u > 20000).sum())}/{len(stats)}")
    print(f"raws 已存 {args.out}")


if __name__ == "__main__":
    main()

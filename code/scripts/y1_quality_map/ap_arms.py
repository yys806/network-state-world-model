# -*- coding: utf-8 -*-
"""1.2.2 AP 对比：能量序 vs 密度序（验证段 300-399，四档预算）"""
import argparse, json, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.hypes_yaml.yaml_utils as yu
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils import eval_utils
import v2xvit_blockmask_v4 as BM

CELLS = 24; Hf, Wf = 100, 352; HDR = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="300:399")
    ap.add_argument("--budgets", default="5120,10240,20480,40960")
    ap.add_argument("--out", default="/home/ubuntu/ap_arms.json")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.frames.split(":")]
    budgets = [int(x) for x in a.budgets.split(",")]

    cfg = yu.load_yaml("/home/ubuntu/ckpt/v2xvit/config.yaml")
    cfg["root_dir"] = cfg["validate_dir"] = "/home/ubuntu/val"
    ds = build_dataset(cfg, visualize=False, train=False)
    dev = torch.device("cuda")
    m = train_utils.create_model(cfg).to(dev).eval()
    sd = torch.load("/home/ubuntu/ckpt/v2xvit/best.pth", map_location="cpu")
    sd = sd.get("model_state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False); BM.install()

    stats = {}
    t0 = time.time()
    for idx in range(lo, hi + 1):
        b = ds.collate_batch_test([ds[idx]]); b["ego"] = train_utils.to_device(b["ego"], dev)
        with torch.no_grad():
            BM.clear_blocks(); BM.clear_quant()
            m(b["ego"]); feat = BM.last_feat()
        L = feat.shape[1]
        core = feat[0, :, :, :, :-3]
        ph = (CELLS - core.shape[1] % CELLS) % CELLS
        pw = (CELLS - core.shape[2] % CELLS) % CELLS
        x = torch.nn.functional.pad(core, (0, 0, 0, pw, 0, ph))
        nbh, nbw = (core.shape[1]+ph)//CELLS, (core.shape[2]+pw)//CELLS
        blk = x.view(L, nbh, CELLS, nbw, CELLS, -1).permute(0, 1, 3, 2, 4, 5)
        en = blk.float().pow(2).sum(dim=(3,4,5)).sqrt().cpu().numpy()
        cells = [(l,i,j) for l in range(1,L) for i in range(nbh) for j in range(nbw)]
        sz = {c: BM.block_bytes(blk[c], tau=0.10, header_bytes=HDR, bits=8) for c in cells}
        for B in budgets:
            for arm, keyf in (("energy", lambda c: en[c]),
                              ("density", lambda c: en[c] / (sz[c] + HDR))):
                order = sorted(cells, key=lambda c: -keyf(c))
                sel, used = [], 0
                for c in order:
                    if used + sz[c] <= B:
                        sel.append(c); used += sz[c]
                keep = np.ones((L, nbh, nbw), np.float32); keep[0] = 1.0
                for c in cells:
                    if c not in set(sel): keep[c] = 0.0
                kg = torch.from_numpy(keep).repeat_interleave(CELLS, 1).repeat_interleave(CELLS, 2)
                with torch.no_grad():
                    BM.set_blocks(kg[:, :Hf, :Wf].unsqueeze(0).to(dev))
                    out = m(b["ego"]); BM.clear_blocks()
                pc = ds.post_process(b, {"ego": out})
                np_of = lambda t: (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))
                key = (B, arm)
                st = stats.setdefault(key, {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)})
                for th in (0.3, 0.5, 0.7):
                    eval_utils.caluclate_tp_fp(torch.from_numpy(np_of(pc[0]).reshape(-1,8,3)),
                                               torch.from_numpy(np_of(pc[1]).reshape(-1)),
                                               torch.from_numpy(np_of(pc[4]).reshape(-1,8,3)), st, th)
                stats.setdefault(key, st)
        if (idx - lo) % 10 == 0:
            print(f"  {idx-lo+1}/{hi-lo+1} 帧{idx} {(time.time()-t0)/(idx-lo+1):.1f}s/帧", flush=True)

    out = {}
    import tempfile
    for key, st in stats.items():
        res = eval_utils.eval_final_results(st, tempfile.mkdtemp())
        vals = [v for v in (res if isinstance(res, (tuple, list)) else [res]) if isinstance(v, (int, float))]
        # 返回顺序 (ap30,mrec,mpre, ap50, ...) 或 (ap30,ap50,ap7)
        ap50 = vals[3] if len(vals) >= 9 else (vals[1] if len(vals) >= 3 else vals[0])
        ap70 = vals[6] if len(vals) >= 9 else (vals[2] if len(vals) >= 3 else float("nan"))
        out[f"{key[0]}_{key[1]}"] = dict(ap50=ap50 * (100 if ap50 <= 1 else 1),
                                         ap70=ap70 * (100 if ap70 <= 1 else 1))
        print(f"{key[0]//1024}kB {key[1]}: AP@0.5 {out[f'{key[0]}_{key[1]}']['ap50']:.2f}  AP@0.7 {out[f'{key[0]}_{key[1]}']['ap70']:.2f}", flush=True)
    json.dump(out, open(a.out, "w"))
    print("完成", a.out, flush=True)


if __name__ == "__main__":
    main()

"""诊断：200–399 段「仅自车 AP=0.00」到底是没输出、还是输出了对不上。

对若干帧分别跑 FULL（全部行）与 EGO_ONLY（只留行 0，其余块掩码置 0），
打印：GT 数、预测框数、预测中心与最近 GT 的距离分布。
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code")
sys.path.insert(0, "/home/ubuntu/v2xvit_tmp")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402
from opencood.tools import train_utils  # noqa: E402

sys.path.insert(0, "/home/ubuntu")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("bm", "/home/ubuntu/v2xvit_blockmask_v4.py")
BM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BM)


def to_dev(o, dev):
    if torch.is_tensor(o):
        return o.to(dev)
    if isinstance(o, dict):
        return {k: to_dev(v, dev) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(to_dev(v, dev) for v in o)
    return o


def centers(arr):
    if torch.is_tensor(arr):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return np.zeros((0, 3))
    if a.ndim == 3:
        return a.mean(axis=1)
    return a[:, :3]


def main():
    frames = [int(x) for x in sys.argv[1:]] or [200, 250, 300, 350, 399]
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

    for idx in frames:
        raw = ds[idx]
        batch = ds.collate_batch_test([raw])
        batch["ego"] = to_dev(batch["ego"], dev)
        ego = batch["ego"]
        with torch.no_grad():
            BM.clear_blocks(); BM.clear_quant(); getattr(BM, "clear_feat_override", lambda: None)()
            model(ego)
            feat = BM.last_feat().detach()
            L, H, W = feat.shape[1], feat.shape[2], feat.shape[3]

            def run(km_rows):
                km = np.zeros((L, H, W), dtype=np.float32)
                for l in km_rows:
                    if l < L:
                        km[l] = 1.0
                BM.clear_blocks(); BM.clear_quant(); getattr(BM, "clear_feat_override", lambda: None)()
                BM.set_blocks(torch.from_numpy(km).unsqueeze(0).to(dev))
                o = model(ego)
                BM.clear_blocks(); BM.clear_quant()
                res = ds.post_process(batch, {"ego": o})
                gtf = res[4] if len(res) >= 5 else res[3]
                pc = res[0] if res[0] is not None else []
                return centers(pc), centers(gtf)

            for tag, rows in (("FULL", list(range(L))), ("EGO_ONLY", [0])):
                pc, gc = run(rows)
                if len(pc) and len(gc):
                    d = np.min(np.linalg.norm(pc[:, None, :2] - gc[None, :, :2], axis=2), axis=1)
                    dtxt = f"pred→GT 最近距离 中位 {np.median(d):.1f} m，最小 {d.min():.1f} m"
                else:
                    dtxt = "（预测或 GT 为空）"
                print(f"frame {idx} {tag:9s}: GT={len(gc):2d} 预测={len(pc):2d}  {dtxt}", flush=True)


if __name__ == "__main__":
    main()

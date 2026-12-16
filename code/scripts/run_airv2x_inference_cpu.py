# -*- coding: utf-8 -*-
"""
在 CPU 上跑 AirV2X 官方推理（7 类，官方权重 net_epoch16.pth）。

做法：把它仓库里 80 处 .cuda() 通过 monkey patch 改成 no-op，
不逐个改源码，保持仓库干净、可随时 git pull 对照上游。

用法（WSL 内）：
  python run_airv2x_inference_cpu.py <model_dir> [--fusion_method intermediate] [--eval_epoch 16]
  python run_airv2x_inference_cpu.py --check-source
"""
import os
from pathlib import Path
import sys

import torch

from airv2x_pipeline.local_reference import restore_source

# ---- 关键：把 .cuda() 变成空操作（CPU 专用）----
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_orig_to = torch.Tensor.to


def _safe_to(self, *args, **kwargs):
    """把 to('cuda'...)/to(device=cuda) 改写成 cpu"""
    if args:
        tgt = args[0]
        if isinstance(tgt, str) and tgt.startswith("cuda"):
            args = ("cpu",) + args[1:]
        elif isinstance(tgt, torch.device) and tgt.type == "cuda":
            args = (torch.device("cpu"),) + args[1:]
    if "device" in kwargs:
        dv = kwargs["device"]
        if (isinstance(dv, str) and dv.startswith("cuda")) or \
           (isinstance(dv, torch.device) and dv.type == "cuda"):
            kwargs["device"] = "cpu"
    return _orig_to(self, *args, **kwargs)


torch.Tensor.to = _safe_to
torch.nn.Module.to = _safe_to

# ---- 关键 3：权重加载里写死了 map_location="cuda:0"，强制改成 cpu ----
_orig_load = torch.load


def _safe_load(*args, **kwargs):
    kwargs["map_location"] = "cpu"
    return _orig_load(*args, **kwargs)


torch.load = _safe_load

# ---- 依赖垫片：仓库只在某个函数体里用 pypcd，但它是 Python2 代码（cStringIO），
#      装不上也跑不了。这里塞一个空实现，避免 import 期失败。实际读 pcd 走 open3d 分支。
import types as _types
if "pypcd" not in sys.modules:
    _m = _types.ModuleType("pypcd")
    _sub = _types.ModuleType("pypcd.pypcd")

    class _StubPointCloud:  # pragma: no cover
        @staticmethod
        def from_path(*a, **k):
            raise RuntimeError("pypcd 未启用，请用 open3d 分支读 pcd")

    _sub.PointCloud = _StubPointCloud
    _m.pypcd = _sub
    sys.modules["pypcd"] = _m
    sys.modules["pypcd.pypcd"] = _sub

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        raise SystemExit(0 if len(sys.argv) > 1 else 2)
    override = os.environ.get("AIRV2X_REPO")
    repo = Path(override).resolve() if override else restore_source()
    if not (repo / "opencood/tools/inference_airv2x.py").is_file():
        raise SystemExit(f"AirV2X inference entry point missing from {repo}")
    if sys.argv[1] == "--check-source":
        print(repo)
        raise SystemExit(0)
    sys.path.insert(0, str(repo))

    # ---- 依赖垫片 2：opencood 的 datasets/__init__.py 会 eager-import 所有数据集，
    #      其中 opv2v 用了 CUDA 扩展 roiaware_pool3d_cuda（我们没编译、也不需要）。
    #      这里先把它塞成空模块，让 import 通过。
    try:
        import opencood.pcdet_utils.roiaware_pool3d as _rp
        if not hasattr(_rp, "roiaware_pool3d_cuda"):
            _rp.roiaware_pool3d_cuda = _types.ModuleType(
                "opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_cuda")
    except Exception as _e:
        print(f"[shim] roiaware 垫片失败（可忽略）：{_e}")

    model_dir = sys.argv[1]
    extra = sys.argv[2:]

    from opencood.tools import inference_airv2x

    # ---- 垫片 3：仓库自身不一致——airv2x 的 post_process 返回 7 个值
    #      (多一个 pred_boxes3d)，而 inference_utils 按 6 个解包。
    #      这里包一层把多余的那个丢掉，不改它源码。
    try:
        from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (
            IntermediateFusionDatasetAirv2x as _IFD)
        _orig_pp = _IFD.post_process

        def _pp(self, *a, **k):
            out = _orig_pp(self, *a, **k)
            if isinstance(out, tuple) and len(out) == 7:
                pb, ps, pl, _boxes3d, gb, gcl, gtl = out
                return pb, ps, pl, gb, gcl, gtl
            return out

        _IFD.post_process = _pp
        print("[shim] post_process 已适配为 6 元组返回")
    except Exception as _e:
        print(f"[shim] post_process 适配失败：{_e}")

    sys.argv = ["inference_airv2x.py", "--model_dir", model_dir,
                "--fusion_method", "intermediate"] + extra

    inference_airv2x.main()

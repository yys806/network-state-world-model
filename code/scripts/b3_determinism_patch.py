# -*- coding: utf-8 -*-
"""B3/B4 通用确定性补丁：在 __getitem__ 入口按帧号定种子。

真正的根因（2026-11-21 更正，见 projects/PIJWM/0.6.4-可复现性根因更正-20261121.md）：
  opencood/utils/pcd_utils.py 第 193-197 行 shuffle_points()
      shuffle_idx = np.random.permutation(points.shape[0])
  每读一份点云就打乱点序，且无种子。intermediate_fusion_dataset.py 第 591 行每个源都调它。
  点序变 -> 体素内点填充顺序变 -> 特征差约 1e-6 相对量级 -> INT8 量化边界翻转 -> 压缩字节变。

为什么必须在 __getitem__ 入口设：
  打乱发生在取数据时。若在推理前才设种子，取数据那一步已用掉不确定的 RNG 状态，
  不同脚本（取帧节奏不同）会拿到不同特征。

  ❌ 旧版注释写的「第 748 行 time_delay_calculation 抽 async 噪声」是错的：
     配置无 wild_setting 段 -> 走 else 分支 -> async_flag=False -> 第 748 行根本不执行。

  实测证据（跨进程，两次独立运行，val 第 0 帧 N_src=11）：
    无补丁：x_sha256 8300b397… / e7061dac…，full_bytes 1,204,153 / 1,204,121（不同）
    有补丁：x_sha256 fe75c64d… / fe75c64d…，full_bytes 1,204,188 / 1,204,188（逐位相同）
    且与 B3 正式跑帧 0 的 1,204,188 一致。

用法（必须在 build_dataset 之前调用）：
    from b3_determinism_patch import install
    install()
"""
import numpy as np

SEED_BASE = 20261121


def install(seed_base=SEED_BASE, verbose=True):
    """给 IntermediateFusionDatasetAirv2x.__getitem__ 打确定性补丁。幂等。"""
    from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import (
        IntermediateFusionDatasetAirv2x as _IFD,
    )

    if getattr(_IFD, "_b3_det_patched", False):
        return _IFD

    orig = _IFD.__getitem__

    def _det_getitem(self, idx):
        np.random.seed(seed_base + int(idx))
        return orig(self, idx)

    _IFD.__getitem__ = _det_getitem
    _IFD._b3_det_patched = True
    if verbose:
        print(f"[b3_det] 已在 __getitem__ 定种子 seed_base={seed_base}")
    return _IFD
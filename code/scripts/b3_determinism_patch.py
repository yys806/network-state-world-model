# -*- coding: utf-8 -*-
"""B3/B4 通用确定性补丁：在 __getitem__ 入口按帧号定种子。

为什么必须在这里设：
  basedataset.py 第 748 行 time_delay_calculation() 用 np.random.uniform 抽 async 噪声，
  没有设种子。这个抽样发生在 __getitem__ 取数据时。
  如果在推理前才设种子，取数据那一步已经用掉了不确定的 RNG 状态，
  不同脚本（取帧节奏不同）会拿到不同特征。

  实测证据：
    b3_determinism2.py（在 __getitem__ 设种子）：帧0 full=1,202,916，1次/7次推理完全一致
    fp_determinism.py（在推理前设种子）：帧0 full=1,202,886，与上面差 30 B
    b3_zero_vs_drop.py 与 b3_mask_after_conv.py 同一配置给 0.4273 / 0.4313（差 0.004）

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
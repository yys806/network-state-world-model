# -*- coding: utf-8 -*-
"""自测：pijwm_bootstrap.ap_from_frames 是否与官方 calculate_ap 完全一致。

做法：造若干组 (fp, tp, gt)，分别用官方 EV.calculate_ap 和我的 ap_from_frames 算，
逐个比较，必须逐位相同（官方会原地改 fp/tp，所以每次都传新副本）。
"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import copy
import os
import sys
import types

import numpy as np

REPO = str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069")
sys.path.insert(0, REPO)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.modules.setdefault("torch", types.ModuleType("torch"))

from opencood.utils import eval_utils_airv2x as EV  # noqa: E402
from pijwm_bootstrap import ap_from_frames  # noqa: E402

# 真实数据里每个检测非 TP 即 FP（fp+tp==1），所以 fp+tp==0 的用例不合法：
# 官方 calculate_ap 在那种情况会 ZeroDivisionError（见 eval_utils_airv2x.py:155）。
cases = [
    # (fp, tp, gt) —— 每个位置恰好一个为 1
    ([1, 0, 1, 0], [0, 1, 0, 1], 4),
    ([0, 0, 0], [1, 1, 0], 3),
    ([1, 1, 1, 1, 1], [1, 1, 0, 0, 0], 5),
    ([0] * 10, [1] * 6 + [0] * 4, 8),
    ([1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], 12),
    ([1, 1, 0], [0, 0, 1], 2),
]

ok = True
print(f"{'用例':>4} {'gt':>4} {'官方':>12} {'本地':>12} {'逐位相同':>9}")
print("-" * 46)
for i, (fp, tp, gt) in enumerate(cases):
    st = {0.5: {"fp": list(fp), "tp": list(tp), "score": [], "gt": gt}}
    ap_off, _, _ = EV.calculate_ap(st, 0.5, False)
    ap_loc = ap_from_frames([{"fp": list(fp), "tp": list(tp), "gt": gt}])
    same = abs(ap_off - ap_loc) < 1e-12
    ok = ok and same
    print(f"{i:>4} {gt:>4} {ap_off:>12.8f} {ap_loc:>12.8f} {'是' if same else '否':>9}")

# 多帧汇总一致性：把两帧拼起来，官方 vs 本地
f1 = {"fp": [1, 0, 1], "tp": [0, 1, 0], "gt": 4}
f2 = {"fp": [0, 1, 0, 0], "tp": [1, 0, 1, 0], "gt": 3}
st = {0.5: {"fp": f1["fp"] + f2["fp"], "tp": f1["tp"] + f2["tp"],
            "score": [], "gt": f1["gt"] + f2["gt"]}}
ap_off, _, _ = EV.calculate_ap(st, 0.5, False)
ap_loc = ap_from_frames([copy.deepcopy(f1), copy.deepcopy(f2)])
same = abs(ap_off - ap_loc) < 1e-12
ok = ok and same
print(f"\n多帧汇总: 官方 {ap_off:.8f}  本地 {ap_loc:.8f}  {'一致' if same else '不一致'}")

# gt=0 边界
z = ap_from_frames([{"fp": [1], "tp": [0], "gt": 0}])
print(f"gt=0 边界返回 {z}（应为 0.0）")
ok = ok and z == 0.0

print(f"\n===== {'全部一致，bootstrap 可用' if ok else '有不一致，必须修'} =====")
sys.exit(0 if ok else 1)

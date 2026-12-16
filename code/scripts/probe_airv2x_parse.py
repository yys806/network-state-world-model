# -*- coding: utf-8 -*-
"""查 AirV2X 官方 parse_seq 为什么在 sceneA 上返回空。"""

from pathlib import Path as _RepoPath
import os as _migration_os
_repo = _RepoPath(__file__).resolve().parents[2]

import os
import sys
import traceback

sys.path.insert(0, str(_migration_os.environ.get("AIRV2X_REPO") or _repo / "code/artifacts/audit/airv2x-reference/e4f233abd069"))

from opencood.utils import airv2x_utils as U

scene = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_native/test/sceneA"
ts = sorted(os.listdir(scene))[0]
tp = os.path.join(scene, ts)
agents = sorted(d for d in os.listdir(tp) if os.path.isdir(os.path.join(tp, d)))
print("时间戳:", ts, "| agent:", agents)

print("\n=== parse_timestamp_agent 单个 ===")
for a in agents[:3]:
    try:
        d = U.parse_timestamp_agent(os.path.join(tp, a))
        print(f"  {a}: 键={list(d.keys())}")
        print(f"    agent_type={d.get('agent_type')}  lidar={d.get('lidars')}")
    except Exception as e:
        print(f"  {a}: 异常 {type(e).__name__}: {e}")
        traceback.print_exc()

print("\n=== parse_timestamp 整个时间戳 ===")
try:
    d = U.parse_timestamp(tp)
    print("  返回条目:", len(d) if hasattr(d, "__len__") else d)
    if hasattr(d, "keys"):
        for k in list(d.keys())[:3]:
            print("   ", k, list(d[k].keys())[:8] if isinstance(d[k], dict) else type(d[k]))
except Exception as e:
    print("  异常", type(e).__name__, e)
    traceback.print_exc()

print("\n=== parse_seq 整个 scene ===")
try:
    d = U.parse_seq(scene)
    print("  返回条目:", len(d))
except Exception as e:
    print("  异常", type(e).__name__, e)
    traceback.print_exc()

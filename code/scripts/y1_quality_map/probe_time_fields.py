#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.4.0 核查①：时间字段语义（只读探测，不改任何数据）。

目的：回答"metadata.pkl / objects.pkl 里到底有没有物理时间"，而不是靠目录名猜。
输出 JSON 到 results/s9v3/probe_time_fields.json。

判定规则（预注册 2.3.9 P3）：
- 能确认"采集/观测时间 + 单位/时基 + 序列边界" → 可报毫秒与频率；
- 否则登记"未核实"，只能用帧序回放。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import glob
import json
import os
import pickle
import re
import statistics
import sys

ROOT = r"D:/shen/PKU/PIJWM/dataset/airv2x_val/val/2025_05_06_08_16_50"
OUT = str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3/probe_time_fields.json")
TIME_HINT = re.compile(r"(time|stamp|ts$|sec|usec|msec|tick|frame_id|frameid)", re.I)


def walk_keys(obj, prefix="", depth=0, out=None):
    if out is None:
        out = []
    if depth > 3:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            out.append(name)
            if isinstance(v, (dict, list)):
                walk_keys(v, name, depth + 1, out)
    elif isinstance(obj, (list, tuple)) and obj:
        walk_keys(obj[0], prefix + "[]", depth + 1, out)
    return out


def main() -> int:
    frames = sorted(glob.glob(os.path.join(ROOT, "timestamp_*")))
    res = {"root": ROOT, "n_frames": len(frames)}

    # 1) 单帧全部 agent 的 metadata 键
    f0 = frames[0]
    per_agent = {}
    all_keys = set()
    for md in sorted(glob.glob(os.path.join(f0, "agent_*", "metadata.pkl"))):
        with open(md, "rb") as fh:
            d = pickle.load(fh)
        ks = walk_keys(d)
        all_keys |= set(ks)
        per_agent[os.path.basename(os.path.dirname(md))] = {
            "top_keys": list(d.keys()) if isinstance(d, dict) else str(type(d)),
            "n_keys": len(ks),
        }
    res["frame0"] = per_agent
    res["all_keys_sample"] = sorted(all_keys)[:120]
    res["time_like_keys"] = sorted({k for k in all_keys if TIME_HINT.search(k)})

    # 2) 运动学反算（复现 0.0.9:31 的做法）
    ego_track = {}
    for fr in frames[:40]:
        for md in glob.glob(os.path.join(fr, "agent_*", "metadata.pkl")):
            aid = os.path.basename(os.path.dirname(md))
            try:
                with open(md, "rb") as fh:
                    d = pickle.load(fh)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            pos = d.get("ego_pos")
            spd = d.get("ego_speed")
            if pos is None or spd is None:
                continue
            try:
                p = [float(x) for x in (pos[:3] if hasattr(pos, "__len__") else pos)]
                v = float(spd) if not hasattr(spd, "__len__") else float(spd[0])
            except Exception:
                continue
            ego_track.setdefault(aid, []).append((os.path.basename(fr), p, v))

    kin = {}
    for aid, seq in ego_track.items():
        dts = []
        for (_, p1, v1), (_, p2, _) in zip(seq, seq[1:]):
            dist = sum((a - b) ** 2 for a, b in zip(p2, p1)) ** 0.5
            if v1 > 0.5:
                dts.append(dist / v1)
        if len(dts) >= 5:
            kin[aid] = {
                "n": len(dts),
                "median_s": round(statistics.median(dts), 4),
                "p05": round(sorted(dts)[max(0, int(0.05 * len(dts)))], 4),
                "p95": round(sorted(dts)[min(len(dts) - 1, int(0.95 * len(dts)))], 4),
            }
    res["kinematic_dt"] = kin

    # 3) 目录序号是否连续（若是目录序号，差分应恒为 1）
    idx = []
    for fr in frames:
        m = re.search(r"timestamp_(\d+)$", fr)
        if m:
            idx.append(int(m.group(1)))
    diffs = [b - a for a, b in zip(sorted(idx), sorted(idx)[1:])]
    res["dir_index"] = {
        "n": len(idx),
        "min": min(idx) if idx else None,
        "max": max(idx) if idx else None,
        "unique_diffs": sorted(set(diffs))[:10],
    }

    # 4) 判定
    verdict = "未核实"
    if res["time_like_keys"]:
        verdict = "存在疑似时间键，仍需人工核单位（见 time_like_keys）"
    res["verdict_P3"] = verdict
    res["note"] = ("目录名 timestamp_NNNNNN 是序号不是时间：差分恒为 1 则不具时间含义；"
                   "若 metadata 无时间键，只能用运动学反算或帧序回放，不得报毫秒/频率。")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("n_frames", "time_like_keys", "kinematic_dt",
                                         "dir_index", "verdict_P3")}, ensure_ascii=False, indent=2))
    print("写出", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

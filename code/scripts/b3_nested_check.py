# -*- coding: utf-8 -*-
"""0.4.2 排查 p=0.25 → 0.50 之间 AP@0.5 回落（GPT 指定只查这一段）。

做法（纯账本分析，不跑推理）：
  对每一帧，比较 0.25 与 0.50 两档的入选块集合：
    - 有多少块是新增的（0.50 有、0.25 无）
    - 有多少块是被挤掉的（0.25 有、0.50 无）——若存在，说明集合不嵌套
    - 新增块与「该帧 GT 覆盖区域」的重叠比例（用块坐标与 GT 中心粗略对应）
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_core import BLK, select_blocks

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
LED = os.path.join(ART, "b3_ledger")
OUT = os.path.join(ART, "b3_nested_check.json")


def load_rows(fn):
    rows = []
    with open(os.path.join(LED, fn), encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        for line in f:
            v = line.rstrip("\n").split(",")
            d = dict(zip(hdr, v))
            rows.append({
                "frame_id": d["frame_id"], "src_idx": int(d["src_idx"]),
                "src_type": d["src_type"], "is_ego": int(d["is_ego"]),
                "blk_r0": int(d["blk_r0"]), "blk_c0": int(d["blk_c0"]),
                "blk_hh": int(d["blk_hh"]), "blk_ww": int(d["blk_ww"]),
                "is_empty": int(d["is_empty"]),
                "payload_bytes": int(d["payload_bytes"]),
                "billed_bytes": int(d["billed_bytes"]),
                "order_key": d["order_key"], "sent": 0, "arrived": 0,
            })
    return rows


files = sorted(f for f in os.listdir(LED) if f.startswith("ledger_") and f.endswith(".csv"))
report = {"frames": {}, "summary": {}}

tot_new = tot_drop = tot_keep = 0

for fn in files:
    rows = load_rows(fn)
    full = sum(r["billed_bytes"] for r in rows if not r["is_empty"] and not r["is_ego"])

    sets = {}
    for p in (0.25, 0.50):
        rws = [dict(r) for r in rows]
        select_blocks(rws, int(np.floor(p * full)))
        key = {(r["src_idx"], r["blk_r0"], r["blk_c0"]) for r in rws if r["sent"]}
        sets[p] = key

    a, b = sets[0.25], sets[0.50]
    new = b - a          # 0.50 新增
    dropped = a - b      # 0.25 有但 0.50 没有（不嵌套的证据）
    keep = a & b

    tot_new += len(new); tot_drop += len(dropped); tot_keep += len(keep)

    # 新增块按源统计
    from collections import Counter
    src_new = Counter(s for s, _, _ in new)
    src_drop = Counter(s for s, _, _ in dropped)

    report["frames"][fn] = {
        "full_bytes": int(full),
        "n_sent_025": len(a), "n_sent_050": len(b),
        "n_keep": len(keep), "n_new": len(new), "n_dropped": len(dropped),
        "nested": len(dropped) == 0,
        "new_by_src": {str(k): v for k, v in sorted(src_new.items())},
        "dropped_by_src": {str(k): v for k, v in sorted(src_drop.items())},
    }
    print(f"{fn}: 0.25 发 {len(a)} 块, 0.50 发 {len(b)} 块 | 共同 {len(keep)} | "
          f"新增 {len(new)} | **被挤掉 {len(dropped)}** | 嵌套={len(dropped)==0}")

report["summary"] = {
    "total_new": tot_new, "total_dropped": tot_drop, "total_keep": tot_keep,
    "all_nested": tot_drop == 0,
}
print(f"\n汇总：新增 {tot_new} 块，被挤掉 {tot_drop} 块，共同 {tot_keep} 块")
print(f"集合是否嵌套（0.25 ⊆ 0.50）：{'是' if tot_drop == 0 else '否 —— 存在被挤掉的块'}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2.4.2 P4：冻结 U(S) 的输入覆盖审计（只读 + CPU 模拟，不跑检测器）。

问题：交付层会产生【任意到手集合】。冻结表 `eval_merged_v2_pred.npz` 能不能给它打分？
做法：
  1) 结构性核查：冻结表里到底有哪些字段，能不能"寻址"任意集合；
  2) 定量核查：用 2.4.1 的账本模拟交付（p=5%、3 档 M），看到手集合
     与表里 8 条固定规则集合的重合率。
输出 results/s9v3/p4_coverage_audit.json
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(_repo / "code/artifacts/experiments/legacy-replay/code"))
from delivery_ledger import Token, DeliveryLedger  # noqa: E402

P = str(_repo / "code/artifacts/experiments/legacy-replay")
NPZ = P + "/results/s9v3/eval_merged_v2_pred.npz"
GEN = P + "/results/s9v3/s9_age_merged.json"
OUT = P + "/results/s9v3/p4_coverage_audit.json"

z = np.load(NPZ, allow_pickle=True)
keys = list(z.keys())
gen = json.load(open(GEN, encoding="utf-8"))
zero_rows = gen["zero_rows"]

# ---------- 1) 结构性：冻结表能寻址什么 ----------
addr = defaultdict(int)
for f, l, k, a in zip(z["frame"], z["layer"], z["kind"], z["age"]):
    addr[(int(f), str(l), str(k), int(a))] += 1
struct = {
    "npz_fields": keys,
    "has_membership_field": any(x in keys for x in ("ids", "slots", "blocks", "members")),
    "n_rows": int(len(z["frame"])),
    "n_unique_keys": len(addr),
    "kinds": sorted({str(k) for k in z["kind"]}),
    "layers": sorted({str(l) for l in z["layer"]}),
    "ages": sorted({int(a) for a in z["age"]}),
    "addressable_domain": "(frame, layer, kind, age) —— 只能寻址 8 条固定规则，不是任意集合",
}

# ---------- 2) 生成侧集合（8 条规则的成员） ----------
sets = defaultdict(dict)  # (frame, layer) -> kind -> frozenset(ids)
bytes_of = defaultdict(dict)  # 同上 -> kind -> [bytes]
for r in zero_rows:
    bid = frozenset((s[0], s[1], s[2], s[3]) for s in r["slots"])
    sets[(int(r["frame"]), str(r["layer"]))][str(r["kind"])] = bid
    bytes_of[(int(r["frame"]), str(r["layer"]))][str(r["kind"])] = [int(s[5]) for s in r["slots"]]

# ---------- 3) 定量：交付模拟 vs 已记录集合 ----------

# ---------- 3b) 同一集合被多条 kind 记录时，冻结分数是否一致 ----------
age_max = max(int(a) for a in z["age"])
pred = {(int(f), str(l), str(k), int(a)): float(v)
        for f, l, k, a, v in zip(z["frame"], z["layer"], z["kind"], z["age"], z["pred_zero_sn"])}
dup_diffs = []
for (f, l), d in sets.items():
    inv = defaultdict(list)
    for kind, sset in d.items():
        inv[sset].append(kind)
    for sset, kinds in inv.items():
        if len(kinds) > 1:
            vals = [pred.get((f, l, k, age_max)) for k in kinds]
            vals = [v for v in vals if v is not None]
            if len(vals) > 1:
                dup_diffs.append(max(vals) - min(vals))
struct["dup_set_groups"] = len(dup_diffs)
struct["dup_set_max_abs_delta_pred"] = float(max(dup_diffs)) if dup_diffs else None
struct["dup_note"] = (f"同集合被多条规则记录 {len(dup_diffs)} 组，"
                      f"冻结分数最大绝对差 = {struct['dup_set_max_abs_delta_pred']}")

res = {"structural": struct, "coverage": {}}
frames = sorted({f for f, _ in sets})[:20]
layers = ["20k", "40k", "60k", "120k"]

total, match = 0, 0
detail = []
for f in frames:
    for l in layers:
        if (f, l) not in sets:
            continue
        recorded = {k: v for k, v in sets[(f, l)].items()}
        for M in (1, 2, 4):
            ids = sorted(recorded["greedy"])
            bl = bytes_of[(f, l)]["greedy"]
            toks = [Token(sequence=f"f{f}", source_id=i[1], observation=0,
                          spatial_id=f"{i[2]}.{i[3]}", codec=i[0], n_bytes=b)
                    for i, b in zip(ids, bl)]
            led = DeliveryLedger(toks, budget_bytes={"20k": 20_000, "40k": 40_000,
                                                     "60k": 60_000, "120k": 120_000}[l],
                                 M=M, c=40_000, p=0.05, delay_slots=0, mode="indep",
                                 enc_delay=0, L=8, seed=f + M)
            r = led.step([t.id for t in toks], tokens=toks, t_obs=0)
            # 到手集合用 (source_id, spatial_id) 表示
            got = frozenset((t.source_id, t.spatial_id) for t in toks if t.id in set(r.on_time_ids))
            # 与 8 条已记录集合逐一比（同样用 (source_id, spatial_id)）
            hit = False
            for k2, s2 in recorded.items():
                ref = frozenset((i[1], f"{i[2]}.{i[3]}") for i in s2)
                if got == ref:
                    hit = True
                    break
            total += 1
            match += int(hit)
            detail.append({"frame": f, "layer": l, "M": M, "n_got": len(got),
                           "n_ref_greedy": len(recorded["greedy"]), "equals_recorded": hit})

res["coverage"] = {
    "n_simulated": total,
    "n_equals_a_recorded_set": match,
    "n_key_addressable": 0,  # 交付集合没有 kind，表里无法按 key 寻址（结构性为 0）
    "fraction_equals": round(match / total, 4) if total else None,
    "detail_sample": detail[:8],
}

# ---------- 4) 判定 ----------
verdict = []
if not struct["has_membership_field"]:
    verdict.append("冻结表无集合成员字段：只能按 (frame,layer,kind,age) 寻址，任意到手集合无法输入")
verdict.append(struct["dup_note"])
verdict.append(f"交付模拟 {total} 次，到手集合恰等于某条已记录规则集合的次数 = {match}"
               f"（{res['coverage']['fraction_equals']}）")
verdict.append("按 key 寻址次数 = 0（交付集合没有 kind 字段，结构性不可寻址）")
res["verdict_P4"] = verdict
res["conclusion"] = ("P4 不过：冻结 pred_zero_sn 不能评价交付产生的任意集合。"
                     "按 2.3.9 止损条款——账本可继续用，但禁止宣称 S5 闭环。")

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)

print(json.dumps({k: res[k] for k in ("structural", "coverage")}, ensure_ascii=False, indent=2)[:2500])
print("\n".join(verdict))
print("写出", OUT)

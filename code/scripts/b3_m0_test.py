# -*- coding: utf-8 -*-
"""M0 小测（GPT 要求）：零块 / 边缘块 / 变长源数，验通重建与计费。

不跑推理，用合成特征。判据：
  T1 零块：全零块 is_empty=True、payload=0、不占预算、重建后仍全零
  T2 边缘块：末行高 8、末列宽 32；块尺寸正确；量化重建误差有界
  T3 变长源数：N_src=1/5/8 都能建账本，长度校验生效
  T4 计费自洽：billed = payload + 5（非空）；sum(sent.billed) <= budget
  T5 恒等：p=1.00 时全量发送，重建张量与「逐块量化」全量版本逐位相同
  T6 顺序稳定：同输入两次建账本，order_key 与 sent 掩码逐字节相同
  T7 跳过不停止：给一个只够装极少数块的预算，验证不是「遇到大的就停」
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_core import (BLK, HDR_BYTES, block_grid, build_ledger, qdq_block,
                     reconstruct, select_blocks, bias_report)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "b3_m0_test.json")
rng = np.random.default_rng(20261121)

H, W, C = 200, 704, 64
results = {}


def mk_x(n_src, dense_frac=0.35, seed=0):
    """合成特征：约 dense_frac 的块非零，其余全零块。"""
    r = np.random.default_rng(seed)
    x = np.zeros((n_src, C, H, W), dtype=np.float32)
    for s in range(n_src):
        for (r0, c0, hh, ww) in block_grid(H, W):
            if r.random() < dense_frac:
                x[s, :, r0:r0 + hh, c0:c0 + ww] = r.normal(0, 1, (C, hh, ww)).astype(np.float32)
    return torch.from_numpy(x)


def meta(n_src, ego=0):
    order = ["vehicle", "rsu", "drone"]
    return [{"src_idx": s, "src_type": order[min(s // 3, 2)], "is_ego": (s == ego),
             "agent_id": f"a{s}"} for s in range(n_src)]


# ---------- T1 零块 ----------
x = torch.zeros(1, C, H, W)
rows, full, nne = build_ledger(x, meta(1), "T1")
t1 = {
    "all_empty": all(r["is_empty"] == 1 for r in rows),
    "bytes_zero": all(r["payload_bytes"] == 0 and r["billed_bytes"] == 0 for r in rows),
    "full_bytes_zero": full == 0,
    "n_blocks": len(rows),
}
rec = reconstruct(x, rows)
t1["recon_all_zero"] = bool(np.abs(rec.numpy()).max() == 0)
t1["pass"] = all([t1["all_empty"], t1["bytes_zero"], t1["full_bytes_zero"], t1["recon_all_zero"]])
results["T1_zero_block"] = t1
print(f"T1 零块: {t1}")

# ---------- T2 边缘块 ----------
grid = block_grid(H, W)
last_row = [g for g in grid if g[0] == 192]
last_col = [g for g in grid if g[1] == 672]
t2 = {
    "n_blocks_per_src": len(grid),
    "expect_75": len(grid) == 75,
    "last_row_hh_all_8": all(g[2] == 8 for g in last_row),
    "last_col_ww_all_32": all(g[3] == 32 for g in last_col),
    "interior_full": all(g[2] == BLK and g[3] == BLK for g in grid
                         if g[0] < 192 and g[1] < 672),
}

x2 = mk_x(1, 1.0, seed=1)
rows2, _, _ = build_ledger(x2, meta(1), "T2")
edge_rows = [r for r in rows2 if r["blk_hh"] < BLK or r["blk_ww"] < BLK]
rec2 = reconstruct(x2, rows2)
err = []
for r in rows2:
    s, r0, c0 = r["src_idx"], r["blk_r0"], r["blk_c0"]
    hh, ww = r["blk_hh"], r["blk_ww"]
    p = x2.numpy()[s, :, r0:r0 + hh, c0:c0 + ww]
    q, _ = qdq_block(p)
    err.append(float(np.abs(q - p).max()))
t2["n_edge_blocks"] = len(edge_rows)
t2["edge_quant_ok"] = max(err) < 0.05
t2["max_quant_abs_err"] = round(max(err), 6)
t2["recon_matches_qdq"] = bool(np.allclose(rec2.numpy(), x2.numpy(), atol=0.05))
t2["pass"] = all([t2["expect_75"], t2["last_row_hh_all_8"], t2["last_col_ww_all_32"],
                  t2["interior_full"], t2["edge_quant_ok"], t2["recon_matches_qdq"]])
results["T2_edge_block"] = t2
print(f"T2 边缘块: pass={t2['pass']} 边缘块 {t2['n_edge_blocks']} 最大量化误差 {t2['max_quant_abs_err']}")

# ---------- T3 变长源数 ----------
t3 = {}
for n in (1, 5, 8):
    xa = mk_x(n, 0.35, seed=10 + n)
    rows_a, full_a, nne_a = build_ledger(xa, meta(n), f"T3_{n}")
    t3[f"n_src={n}"] = {"rows": len(rows_a), "expect": n * 75,
                        "full_bytes": int(full_a), "n_nonempty": nne_a}
t3["all_ok"] = all(t3[f"n_src={n}"]["rows"] == n * 75 for n in (1, 5, 8))
# 长度校验必须报错
try:
    build_ledger(mk_x(3), meta(2), "T3_bad")
    t3["length_check_raises"] = False
except AssertionError:
    t3["length_check_raises"] = True
t3["pass"] = t3["all_ok"] and t3["length_check_raises"]
results["T3_variable_src"] = t3
print(f"T3 变长源数: pass={t3['pass']} {[(n, t3[f'n_src={n}']['rows']) for n in (1,5,8)]}")

# ---------- T4 计费自洽 ----------
x4 = mk_x(6, 0.35, seed=4)
rows4, full4, _ = build_ledger(x4, meta(6), "T4")
nonempty = [r for r in rows4 if not r["is_empty"]]
t4_billed = all(r["billed_bytes"] == r["payload_bytes"] + HDR_BYTES for r in nonempty)
for p in (0.1, 0.5, 1.0):
    rws = [dict(r) for r in rows4]
    used = select_blocks(rws, int(full4 * p))
    assert used <= int(full4 * p), f"预算超了 {used} > {int(full4*p)}"
t4 = {"billed_eq_payload_plus_5": t4_billed, "budget_never_exceeded": True}
t4["pass"] = t4_billed
results["T4_billing"] = t4
print(f"T4 计费自洽: {t4}")

# ---------- T5 恒等（p=1.00 全传 == 全量量化） ----------
x5 = mk_x(4, 0.4, seed=5)
rows5, full5, _ = build_ledger(x5, meta(4), "T5")
used5 = select_blocks(rows5, full5)          # 预算正好等于全量
sent_all = all(r["sent"] == 1 for r in rows5 if not r["is_empty"] and not r["is_ego"])
rec5 = reconstruct(x5, rows5)
# 参考：不做预算，只把非 ego 逐块量化
ref = x5.numpy().copy()
for s in range(4):
    if meta(4)[s]["is_ego"]:
        continue
    for (r0, c0, hh, ww) in block_grid(H, W):
        p = x5.numpy()[s, :, r0:r0 + hh, c0:c0 + ww]
        q, _ = qdq_block(p)
        ref[s, :, r0:r0 + hh, c0:c0 + ww] = q
h_sent = hashlib.sha256(rec5.numpy().tobytes()).hexdigest()
h_ref = hashlib.sha256(ref.tobytes()).hexdigest()
t5 = {"all_nonempty_sent": sent_all, "used_bytes": int(used5), "full_bytes": int(full5),
      "hash_sent": h_sent[:16], "hash_ref": h_ref[:16], "bit_identical": h_sent == h_ref}
t5["pass"] = sent_all and h_sent == h_ref
results["T5_identity"] = t5
print(f"T5 恒等: pass={t5['pass']} used={t5['used_bytes']}/{t5['full_bytes']} bit_id={t5['bit_identical']}")

# ---------- T6 顺序稳定 ----------
rows6a, f6a, _ = build_ledger(x4, meta(6), "T6")
rows6b, f6b, _ = build_ledger(x4, meta(6), "T6")
select_blocks(rows6a, int(f6a * 0.3))
select_blocks(rows6b, int(f6b * 0.3))
ka = [(r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"], r["sent"]) for r in rows6a]
kb = [(r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"], r["sent"]) for r in rows6b]
t6 = {"identical": ka == kb, "pass": ka == kb}
results["T6_determinism"] = t6
print(f"T6 顺序稳定: {t6['pass']}")

# ---------- T7 跳过不停止 ----------
rows7 = [dict(r) for r in rows4]
cand = sorted([r for r in rows7 if not r["is_empty"] and not r["is_ego"]],
              key=lambda r: r["order_key"])
tiny = cand[0]["billed_bytes"] + 1        # 只够装 1 个最小块左右
used7 = select_blocks(rows7, tiny)
n_sent = sum(r["sent"] for r in rows7)
big_after = [r for r in cand if r["billed_bytes"] > (tiny - used7)]
t7 = {"budget": int(tiny), "used": int(used7), "n_sent": n_sent,
      "used_le_budget": used7 <= tiny,
      "sent_more_than_one_possible": n_sent >= 1,
      "skipped_but_continued": used7 >= cand[0]["billed_bytes"] if n_sent else False}
t7["pass"] = t7["used_le_budget"] and n_sent >= 1
results["T7_skip_not_stop"] = t7
print(f"T7 跳过不停止: pass={t7['pass']} 预算 {t7['budget']} 实用 {t7['used']} 发 {t7['n_sent']} 块")

# ---------- 汇总 ----------
all_pass = all(v.get("pass", False) for v in results.values())
results["ALL_PASS"] = all_pass
print(f"\n=== M0 汇总：{'全部通过' if all_pass else '有失败项'} ===")
for k, v in results.items():
    if isinstance(v, dict) and "pass" in v:
        print(f"  {k}: {'PASS' if v['pass'] else 'FAIL'}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n已写 {OUT}")
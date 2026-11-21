# -*- coding: utf-8 -*-
"""B3 核心：预算闭环的块级账本与截断。

按 `projects/PIJWM/specs/规格C-理想链路闭环-B3-v2.md` 实现。

关键约定（与规格一致，改动必须改规格）：
  - 块：48 格 = 19.2 m，每源 5×15 = 75 块，边缘块按有效尺寸
  - 量化：逐块 INT8（块内最大绝对值缩放），zlib level 6 压缩
  - 计费：billed = payload + 5 B/块（块号 1 B + scale 4 B）
  - 顺序：order_key = sha256(seed|frame_id|src|r0|c0)[:16]，升序
  - 装不下跳过继续；空块不发送不占预算
  - 预算：相对档 floor(p × full_bytes)，full_bytes 只计非 ego 的非空块
"""
import hashlib
import zlib

import numpy as np
import torch

BLK = 48
HDR_BYTES = 5          # 块号 1 B + scale 4 B
META_BYTES = 3         # 每块 24 bit 置信度摘要（元数据，按研究者设计「置信度图按 token 传摘要」）
SEED = "20261121"
SEED2 = "20261122"
EPS = 1e-8


def block_grid(H, W):
    """返回 [(r0, c0, hh, ww), ...]，行优先。"""
    out = []
    for r0 in range(0, H, BLK):
        for c0 in range(0, W, BLK):
            out.append((r0, c0, min(BLK, H - r0), min(BLK, W - c0)))
    return out


def qdq_block(p):
    """逐块 INT8 量化→解量化，返回 (重建块, scale)。全零块返回原样 + scale=0。"""
    amax = float(np.abs(p).max())
    if amax <= 0:
        return np.zeros_like(p), 0.0
    scale = amax / 127.0
    q = np.clip(np.round(p / scale), -127, 127).astype(np.int8)
    return (q.astype(np.float32) * scale).astype(p.dtype), scale


def encode_block(p):
    """返回 (payload_bytes, scale, is_empty)。"""
    amax = float(np.abs(p).max())
    if amax <= 0:
        return 0, 0.0, True
    scale = amax / 127.0
    q = np.clip(np.round(p / scale), -127, 127).astype(np.int8)
    return len(zlib.compress(q.tobytes(), 6)), scale, False


def order_key(seed, frame_id, src, r0, c0):
    s = f"{seed}|{frame_id}|{src}|{r0}|{c0}".encode()
    return hashlib.sha256(s).hexdigest()[:16]


def build_ledger(x, src_meta, frame_id, seed=SEED):
    """为单帧建账本。

    x: (N_src, C, H, W) float32 tensor/numpy
    src_meta: list of dict，长度必须 == N_src，每项含 src_idx/src_type/is_ego/agent_id
    返回 (rows, full_bytes, n_nonempty)
    """
    X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    N, C, H, W = X.shape
    assert len(src_meta) == N, f"src_meta 长度 {len(src_meta)} != N_src {N}"
    grid = block_grid(H, W)

    rows = []
    full_bytes = 0
    n_nonempty = 0
    for s in range(N):
        m = src_meta[s]
        for (r0, c0, hh, ww) in grid:
            p = X[s, :, r0:r0 + hh, c0:c0 + ww]
            payload, scale, is_empty = encode_block(p)
            billed = payload + (0 if is_empty else HDR_BYTES + META_BYTES)
            rows.append({
                "frame_id": frame_id,
                "src_idx": s,
                "src_type": m["src_type"],
                "is_ego": int(bool(m["is_ego"])),
                "agent_id": str(m.get("agent_id", "")),
                "blk_r0": r0, "blk_c0": c0,
                "blk_hh": hh, "blk_ww": ww,
                "is_empty": int(is_empty),
                "raw_bytes": 0 if is_empty else int(C * hh * ww),
                "payload_bytes": int(payload),
                "billed_bytes": int(billed),
                "scale": float(scale),
                "order_key": order_key(seed, frame_id, s, r0, c0),
                "sent": 0,
                "arrived": 0,
            })
            if not is_empty and not m["is_ego"]:
                full_bytes += billed
                n_nonempty += 1
    return rows, full_bytes, n_nonempty


def select_blocks(rows, budget_bytes):
    """按 order_key 升序选块，装不下跳过。只选非 ego、非空块。返回实际计费字节。"""
    cand = [r for r in rows if r["is_empty"] == 0 and r["is_ego"] == 0]
    cand.sort(key=lambda r: (r["order_key"], r["src_idx"], r["blk_r0"], r["blk_c0"]))
    used = 0
    for r in cand:
        if used + r["billed_bytes"] <= budget_bytes:
            r["sent"] = 1
            r["arrived"] = 1
            used += r["billed_bytes"]
    return used


def reconstruct(x, rows, sent_only=True):
    """按账本重建特征：sent（到达）的块用解量化值，其余补零。ego 源原样保留。"""
    X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    N, C, H, W = X.shape
    out = np.zeros_like(X)
    idx = {(r["src_idx"], r["blk_r0"], r["blk_c0"]): r for r in rows}
    for s in range(N):
        is_ego = any(r["src_idx"] == s and r["is_ego"] == 1 for r in rows)
        if is_ego:
            out[s] = X[s]                      # ego 走本地，不经链路
            continue
        for r0 in range(0, H, BLK):
            for c0 in range(0, W, BLK):
                r = idx.get((s, r0, c0))
                if r is None:
                    continue
                hh, ww = r["blk_hh"], r["blk_ww"]
                if r["is_empty"]:
                    continue                    # 空块补零（本来就是零）
                if sent_only and r["arrived"] == 0:
                    continue
                p = X[s, :, r0:r0 + hh, c0:c0 + ww]
                rec, _ = qdq_block(p)
                out[s, :, r0:r0 + hh, c0:c0 + ww] = rec
    return torch.from_numpy(out) if hasattr(x, "detach") else out


def bias_report(rows):
    """按源统计发送份额；并按「源类型 × 是否边缘块」分组。"""
    from collections import defaultdict
    sent_by_src = defaultdict(int)
    cand_by_src = defaultdict(int)
    sent_by_grp = defaultdict(int)
    cand_by_grp = defaultdict(int)
    for r in rows:
        if r["is_empty"]:
            continue
        if r["is_ego"]:
            continue
        edge = int(r["blk_hh"] < BLK or r["blk_ww"] < BLK)
        grp = f"{r['src_type']}|edge={edge}"
        cand_by_src[r["src_idx"]] += 1
        cand_by_grp[grp] += 1
        if r["sent"]:
            sent_by_src[r["src_idx"]] += 1
            sent_by_grp[grp] += 1
    tot_sent = sum(sent_by_src.values()) or 1
    tot_cand = sum(cand_by_src.values()) or 1
    return {
        "by_src": {str(k): {"sent": v, "cand": cand_by_src[k],
                            "sent_share": round(v / tot_sent, 4),
                            "cand_share": round(cand_by_src[k] / tot_cand, 4)}
                   for k, v in sorted(sent_by_src.items())},
        "by_group": {k: {"sent": v, "cand": cand_by_grp[k]}
                     for k, v in sorted(sent_by_grp.items())},
    }
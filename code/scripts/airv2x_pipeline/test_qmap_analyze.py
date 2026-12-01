#!/usr/bin/env python3
"""qmap_analyze.py 的本地自测：造一份结构完全相同的合成 pkl，验证 dTP/dFP 计算正确。

判据（写死，不通过就是脚本有 bug）：
  构造 BASE 每帧 5 TP + 2 FP；DEL 每帧 3 TP + 2 FP（删一组掉了 2 个 TP）
  → 应算出 dTP@0.5 = -2、dFP@0.5 = 0、dTPmFP@0.5 = -2
"""
import pickle, os, sys, subprocess, tempfile
import numpy as np

THS = [0.3, 0.5, 0.7]
NFRAME = 6
NPICK = 3


def build():
    info = {}
    stats = {}
    for p in ["B180K", "B360K"]:
        st = {th: {"tp": [], "fp": [], "gt": 0} for th in THS}
        stats[p] = st
        table = {}

        def emit(ntp, nfp, cur):
            """按真实语义追加：每帧 n_pred=ntp+nfp 个框，tp 列表写 0/1 标记、fp 列表写互补标记。
            长度必须相等（源码有 len(tp增长)==n_pred 的断言）。"""
            n0 = len(cur[0.5]["tp"])
            for th in THS:
                st[th]["tp"].extend([1] * ntp + [0] * nfp)
                st[th]["fp"].extend([0] * ntp + [1] * nfp)
            n1 = len(cur[0.5]["tp"])
            return {th: (n0, n1) for th in THS}

        base_list, del_lists = [], {f"DEL_G{i:02d}": [] for i in range(NPICK)}
        for fi in range(NFRAME):
            # 注意：真实代码里 tp/fp 是本帧该策略的增量，这里按顺序追加，等价
            brec = {"frame_id": 1000 + fi, "dev": False, "gt": 10}
            brec["seg"] = emit(5, 2, st)          # BASE: 5 TP / 2 FP
            base_list.append(brec)
            for gi in range(NPICK):
                rec = {"frame_id": 1000 + fi, "dev": False, "gt": 10,
                       "deleted": 2, "del_bytes": 1000 * (gi + 1), "g_energy": 0.1 * (gi + 1),
                       "gid": f"(0, {gi}, 0)", "in_base": 2, "valid": 1,
                       "base_blocks": 30, "base_used": 180000, "n_groups": 64}
                rec["seg"] = emit(3, 2, st)       # DEL: 3 TP / 2 FP（掉 2 个 TP）
                del_lists[f"DEL_G{gi:02d}"].append(rec)
        table["BASE_B180K" if p == "B180K" else "BASE_B360K"] = base_list
        suffix = "B180K" if p == "B180K" else "B360K"
        for gi in range(NPICK):
            table[f"DEL_G{gi:02d}_{suffix}"] = del_lists[f"DEL_G{gi:02d}"]
        info[p] = table
    return {"idxs": list(range(NFRAME)), "is_dev": [False] * NFRAME,
            "stats": stats, "info": info}


def main():
    d = build()
    tmp = tempfile.mkdtemp()
    pkl = os.path.join(tmp, "qmap_fake.pkl")
    with open(pkl, "wb") as fh:
        pickle.dump(d, fh)
    print("合成 pkl:", pkl)

    here = os.path.dirname(os.path.abspath(__file__))
    analyzer = os.path.join(here, "qmap_analyze.py")
    r = subprocess.run([sys.executable, analyzer, pkl, tmp],
                       capture_output=True, text=True)
    print("--- 分析脚本 stdout ---")
    print(r.stdout)
    if r.returncode != 0:
        print("--- stderr ---")
        print(r.stderr[-2000:])
        raise SystemExit("分析脚本崩溃")

    # ---- 验收：读 CSV 核对 ----
    import csv
    rows = list(csv.DictReader(open(os.path.join(tmp, "qmap_rows.csv"), encoding="utf-8")))
    expect = NFRAME * NPICK * 2        # 帧 × 组 × 预算
    assert len(rows) == expect, f"行数 {len(rows)} != 期望 {expect}"
    bad = [r_ for r_ in rows
           if float(r_["dTP@0.5"]) != -2 or float(r_["dFP@0.5"]) != 0 or float(r_["dTPmFP@0.5"]) != -2]
    assert not bad, f"{len(bad)} 行数值不符，例：{bad[0] if bad else ''}"
    # 每字节价值应随 g_energy 上升而下降（能量大=删字节多=每字节价值小）
    print(f"\n✓ 行数 {len(rows)} 正确")
    print("✓ 全部行 dTP@0.5=-2 / dFP@0.5=0 / dTPmFP@0.5=-2 正确")
    print("✓ 合成自测通过，分析脚本的 seg 切片与差值计算可用")


if __name__ == "__main__":
    main()

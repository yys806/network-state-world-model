#!/usr/bin/env python3
"""qmap_label.py 输出 → 组删除边际价值表（第 2 段第 1 步的分析）

实际结构（已读 qmap_label.py 核实，2026-11-30）：
  info[p] = {
    "BASE_B180K"   : [rec, ...],     # 每帧一条
    "DEL_G00_B180K": [rec, ...],     # 每帧一条，NPICK=8 → G00..G07
    ...
  }
  rec = {"take","used","n_low","dev","gt","seg":{th:(n0,n1)},
         "frame_id","base_used","base_blocks","n_groups",
         "deleted","del_bytes","g_energy","gid","in_base","valid"}   # 全部平铺
  stats[p][th] = {"tp":[...], "fp":[...], "gt":int}   # tp/fp 按检测框逐条追加
"""
import pickle, sys, os, csv, re
import numpy as np

THS = [0.3, 0.5, 0.7]


def cnt(stats_p, th, seg_th):
    """tp/fp 列表里是【每个预测框的 0/1 标记】，长度 == n_pred（源码断言可证）。
    所以 TP 数必须 sum 而不是 len——用 len 得到的是预测框数，会让所有 dTP/dFP 失真。
    2026-11-30 由 test_qmap_analyze.py 合成自测抓出。"""
    n0, n1 = seg_th
    return int(sum(stats_p[th]["tp"][n0:n1])), int(sum(stats_p[th]["fp"][n0:n1]))


def _spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def main(pkl_path, out_dir=None, drop_empty=True):
    with open(pkl_path, "rb") as fh:
        d = pickle.load(fh)
    stats, info = d["stats"], d["info"]
    out_dir = out_dir or os.path.dirname(pkl_path)

    rows = []
    for p, table in info.items():
        base_keys = [k for k in table if k.startswith("BASE_")]
        for bkey in base_keys:
            btag = bkey[len("BASE_"):]                        # "B180K"
            base_list = table[bkey]
            del_keys = [k for k in table if k.startswith("DEL_") and k.endswith("_" + btag)]
            for fi, brec in enumerate(base_list):
                for dk in del_keys:
                    if fi >= len(table[dk]):
                        continue
                    rec = table[dk][fi]
                    if rec.get("deleted", 0) == 0 and drop_empty:
                        continue
                    row = {
                        "policy": p, "budget": btag, "group": dk.split("_")[1],
                        "frame_idx": fi, "frame_id": rec.get("frame_id", -1),
                        "is_dev": int(bool(brec.get("dev", False))),
                        "gt": rec.get("gt", 0),
                        "gid": rec.get("gid", ""),
                        "g_energy": rec.get("g_energy", 0.0),
                        "in_base": rec.get("in_base", 0),
                        "deleted": rec.get("deleted", 0),
                        "del_bytes": rec.get("del_bytes", 0),
                        "base_blocks": rec.get("base_blocks", 0),
                        "base_used": rec.get("base_used", 0),
                        "n_groups": rec.get("n_groups", 0),
                    }
                    g = re.findall(r"-?\d+", rec.get("gid", "") or "")
                    row["layer"] = int(g[0]) if len(g) >= 3 else -1
                    row["grow"] = int(g[1]) if len(g) >= 3 else -1
                    row["gcol"] = int(g[2]) if len(g) >= 3 else -1
                    ok = True
                    for th in THS:
                        if th not in brec["seg"] or th not in rec["seg"]:
                            ok = False
                            break
                        btp, bfp = cnt(stats[p], th, brec["seg"][th])
                        dtp, dfp = cnt(stats[p], th, rec["seg"][th])
                        row["dTP@%.1f" % th] = dtp - btp
                        row["dFP@%.1f" % th] = dfp - bfp
                    if not ok:
                        continue
                    row["dTPmFP@0.5"] = row["dTP@0.5"] - row["dFP@0.5"]
                    row["dTPmFP@0.7"] = row["dTP@0.7"] - row["dFP@0.7"]
                    rows.append(row)

    if not rows:
        print("没有可用样本（全部 deleted==0 或 seg 缺失）。检查 NPICK / 基线。")
        return

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "qmap_rows.csv")
    keys = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("明细 ->", csv_path, "| 行数", len(rows))

    for b in sorted({r["budget"] for r in rows}):
        sub = [r for r in rows if r["budget"] == b]
        if len(sub) < 10:
            continue
        en = np.array([r["g_energy"] for r in sub], float)
        qs = np.quantile(en, [0.2, 0.4, 0.6, 0.8])
        print("\n=== %s  n=%d  (非空删样本) ===" % (b, len(sub)))
        print("  %-8s %5s %10s %8s %8s %10s %10s"
              % ("能量档", "n", "能量中位", "dTP@.5", "dFP@.5", "dTPmFP@.5", "平均删字节"))
        for lo, hi, tag in [(-1e18, qs[0], "Q1最低"), (qs[0], qs[1], "Q2"), (qs[1], qs[2], "Q3"),
                            (qs[2], qs[3], "Q4"), (qs[3], 1e18, "Q5最高")]:
            g = [r for r in sub if lo <= r["g_energy"] < hi]
            if not g:
                continue
            print("  %-8s %5d %10.4f %+8.3f %+8.3f %+10.3f %10d"
                  % (tag, len(g), np.median([r["g_energy"] for r in g]),
                     np.mean([r["dTP@0.5"] for r in g]),
                     np.mean([r["dFP@0.5"] for r in g]),
                     np.mean([r["dTPmFP@0.5"] for r in g]),
                     int(np.mean([r["del_bytes"] for r in g]))))
        vb = np.array([abs(r["dTPmFP@0.5"]) / max(1, r["del_bytes"]) for r in sub], float)
        print("  |dTPmFP| 每字节价值 vs 组能量  Spearman = %.3f" % _spearman(en, vb))

    print("\n判读：dTP 应为负（删块掉召回），dFP 也应为负（删块少误检）；"
          "\n真信号是 |dTPmFP|：高能档显著大于低能档 → 组能量是有效重要性代理，可直接作 g(·) 基线特征；"
          "\nSpearman 接近 0 → 需要更强特征（结构/遮挡/距原点距离），这正是第 2 段要学的映射的价值。")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python qmap_analyze.py <qmap.pkl> [out_dir]")
        raise SystemExit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

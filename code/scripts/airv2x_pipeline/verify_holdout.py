#!/usr/bin/env python3
"""独立复算 2.3.3 的 holdout AP，验证 seg 切片拼接是否可信。

做法：不依赖 opencood，自己用 tp/fp/gt 复现 eval_final_results 的口径
（对 tp/fp 做 cumsum，无 score 排序），与 s3v233.json 里已报的 split.holdout 对比。

判定：
  差值 ≤ 0.05（AP 抖动）→ 拼接口径可信，2.3.3 的 holdout 数字可用
  差值 > 0.05            → 要么 eval 内部用了 score 排序，要么切片有错，必须查
"""
import pickle, json, sys, os
import numpy as np

THS = (0.3, 0.5, 0.7)


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_from(tp, fp, gt):
    if gt <= 0 or len(tp) == 0:
        return float("nan")
    tp = np.asarray(tp, float); fp = np.asarray(fp, float)
    ctp = np.cumsum(tp); cfp = np.cumsum(fp)
    rec = ctp / gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    return voc_ap(rec, prec) * 100.0


def main(pkl, js):
    d = pickle.load(open(pkl, "rb"))
    stats, info, is_dev = d["stats"], d["info"], np.array(d["is_dev"], bool)
    rep = json.load(open(js, encoding="utf-8"))
    if "split" not in rep:
        print("json 里没有 split 段"); return

    print("字段名 — stats[p][th] 的 keys:", list(stats[list(stats)[0]][0.5].keys()))
    has_score = "score" in stats[list(stats)[0]][0.5]
    if has_score:
        n_tp = len(stats[list(stats)[0]][0.5]["tp"])
        n_sc = len(stats[list(stats)[0]][0.5]["score"])
        print(f"score 列表存在：len(score)={n_sc} vs len(tp)={n_tp}  {'一致' if n_sc==n_tp else '★不一致'}")
    else:
        print("score 字段不存在（则 2.3.3 里那句 += 走的是空列表，不影响）")

    worst = 0.0
    for p, table in info.items():
        # 兼容两种结构：2.3.3 的 info[p] 是 list（每帧一条）；qmap_label 的是 dict（策略名→list）
        if isinstance(table, dict):
            it = table.get("BASE_B180K") or next(iter(table.values()), None)
        else:
            it = table
        if not it:
            continue
        dev_flags = np.array([bool(x.get("dev", False)) for x in it], bool)
        assert len(dev_flags) == len(is_dev), (len(dev_flags), len(is_dev))
        for tag, mask in (("all", np.ones(len(it), bool)), ("holdout", ~dev_flags)):
            sel = np.nonzero(mask)[0]
            mine = {}
            for th in THS:
                tp, fp = [], []
                for f in sel:
                    a0, a1 = it[f]["seg"][th]
                    tp += list(stats[p][th]["tp"][a0:a1])
                    fp += list(stats[p][th]["fp"][a0:a1])
                gt = int(sum(it[f]["gt"] for f in sel))
                mine[th] = ap_from(tp, fp, gt)
            ref = rep["split"].get(p, {}).get(tag, {})
            r = (ref.get("AP30"), ref.get("AP50"), ref.get("AP70"))
            m = (mine[0.3], mine[0.5], mine[0.7])
            dmax = max(abs((a if a is not None else np.nan) - b) for a, b in zip(m, r) if b is not None)
            worst = max(worst, 0 if np.isnan(dmax) else dmax)
            print(f"{p:14s} {tag:7s} 我复算={tuple(round(x,2) for x in m)}  报告={r}  最大差={dmax:.3f}")

    print(f"\n{'✓' if worst <= 0.05 else '★'} 全局最大差 = {worst:.3f}")
    print("结论：", "seg 切片拼接口径可信，2.3.3 holdout 数字可用" if worst <= 0.05
          else "拼接口径与报告不一致，必须查 eval_final_results 是否用 score 排序")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

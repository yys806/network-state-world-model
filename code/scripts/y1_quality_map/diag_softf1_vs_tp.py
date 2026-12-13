"""诊断：soft F1 标签能不能预测"实际检测增益"（零 GPU、只用已存文件）。

输入：
  results/s9v3/eval_merged_v2_pred.npz      —— 每行 OOF 分数 pred_zero_sn（frame/layer/kind）
  results/s9v3/s9_age_merged.json           —— 每行 soft_f1 / k / bytes
  results/s9v3/gateA_u0_vs_greedy.json      —— 40k 两臂逐帧真实 tp/fp/gt
  results/s9v3/gateA_20k.json               —— 20k 两臂逐帧真实 tp/fp/gt

输出（打印 + 写 JSON）：
  1. 两臂之间的 Δsoft_f1 与 Δtp 的相关（Pearson/Spearman）与线性斜率；
  2. 混淆表：Δsoft_f1>0 时，Δtp 的分布（>0 / =0 / <0）；
  3. 两臂各自的 soft_f1 与实际 tp 的总体相关（跨帧）；
  4. 若把"按 soft_f1 选"当作第 3 臂，与"按实际 tp 选"的 oracle 差多少（只用这两臂可比）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "s9v3")


def load():
    with np.load(os.path.join(RES, "eval_merged_v2_pred.npz"), allow_pickle=False) as d:
        frame = d["frame"].tolist()
        layer = d["layer"].tolist()
        kind = d["kind"].tolist()
        score = d["pred_zero_sn"].astype(float).tolist()
    pred = {(f, l, k): s for f, l, k, s in zip(frame, layer, kind, score, strict=True)}

    rows = {}
    with open(os.path.join(RES, "s9_age_merged.json"), encoding="utf-8") as fh:
        for row in json.load(fh)["rows"]:
            rows[(row["frame"], row["layer"], row["kind"])] = row
    return pred, rows


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(pred, rows, gate_file, layer):
    with open(os.path.join(RES, gate_file), encoding="utf-8") as fh:
        gate = json.load(fh)
    per = {}
    for rec in gate["per_frame"]:
        per[(rec["frame"], rec["arm"])] = rec

    out = {"layer": layer, "gate_file": gate_file, "frames": 0}
    ds, dt, dk, db = [], [], [], []
    both_higher = same = lower = 0
    sf_vals, tp_vals = [], []
    for frame in sorted({f for f, _ in per}):
        g, u = per.get((frame, "G")), per.get((frame, "U0"))
        if not g or not u:
            continue
        rg, ru = rows.get((frame, layer, "greedy")), None
        # U0 = 该帧该层 pred 分数最高的一行
        cand = [(pred[key], key) for key in pred if key[0] == frame and key[1] == layer]
        if not cand or rg is None:
            continue
        top = max(cand)
        ru = rows.get(top[1])
        if ru is None:
            continue
        d_sf = ru["soft_f1"] - rg["soft_f1"]
        d_tp = sum(u["tp"]) - sum(g["tp"])
        ds.append(d_sf); dt.append(d_tp)
        dk.append(ru["k"] - rg["k"]); db.append(ru["bytes"] - rg["bytes"])
        sf_vals += [rg["soft_f1"], ru["soft_f1"]]
        tp_vals += [sum(g["tp"]), sum(u["tp"])]
        if d_sf > 0 and d_tp > 0:
            both_higher += 1
        elif d_sf > 0 and d_tp == 0:
            same += 1
        elif d_sf > 0 and d_tp < 0:
            lower += 1
        out["frames"] += 1

    ds, dt = np.array(ds), np.array(dt)
    out["delta_softf1_mean"] = float(ds.mean())
    out["delta_tp_mean"] = float(dt.mean())
    out["pearson_dsf_dtp"] = float(np.corrcoef(ds, dt)[0, 1]) if len(ds) > 2 else None
    out["spearman_dsf_dtp"] = spearman(ds, dt)
    out["slope_tp_per_softf1"] = float(np.polyfit(ds, dt, 1)[0]) if len(ds) > 2 else None
    out["delta_k_mean"] = float(np.mean(dk))
    out["delta_bytes_mean"] = float(np.mean(db))
    out["when_dsf_positive"] = {"dtp_positive": both_higher, "dtp_zero": same, "dtp_negative": lower}
    out["corr_softf1_vs_tp_overall"] = spearman(sf_vals, tp_vals)

    # 关键：模型分数能否在同帧内按真实 soft_f1 排序？greedy 与 argmax 各处于真实分布的什么百分位？
    per_frame_rho, greedy_pct, top_pct = [], [], []
    n_better = 0
    for frame in sorted({f for f, _ in per}):
        cand = [key for key in pred if key[0] == frame and key[1] == layer and key in rows]
        if len(cand) < 3:
            continue
        s = np.array([pred[k] for k in cand])
        y = np.array([rows[k]["soft_f1"] for k in cand])
        rho = spearman(s, y)
        if np.isfinite(rho):
            per_frame_rho.append(rho)
        order = np.argsort(np.argsort(y)).astype(float) / (len(y) - 1)
        gi = [i for i, k in enumerate(cand) if k[2] == "greedy"]
        ti = int(np.argmax(s))
        top_pct.append(float(order[ti]))
        if gi:
            greedy_pct.append(float(order[gi[0]]))
            if order[ti] > order[gi[0]] + 1e-9:
                n_better += 1
    out["per_frame_spearman_pred_vs_softf1_median"] = float(np.median(per_frame_rho)) if per_frame_rho else None
    out["greedy_true_pctile_mean"] = float(np.mean(greedy_pct)) if greedy_pct else None
    out["top_pred_true_pctile_mean"] = float(np.mean(top_pct)) if top_pct else None
    out["frames_top_beats_greedy_in_truth"] = n_better
    out["frames_with_greedy"] = len(greedy_pct)
    # 严格胜负（不靠名次）：直接比较原始 soft_f1；并用 gateA 记录的字节核对是否同一行
    win = tie = loss = 0
    byte_match = byte_total = 0
    for frame in sorted({f for f, _ in per}):
        g, u = per.get((frame, "G")), per.get((frame, "U0"))
        cand = [(pred[key], key) for key in pred if key[0] == frame and key[1] == layer]
        if not g or not u or not cand:
            continue
        rg = rows.get((frame, layer, "greedy"))
        ru = rows.get(max(cand)[1])
        if rg is None or ru is None:
            continue
        d = ru["soft_f1"] - rg["soft_f1"]
        if d > 1e-12:
            win += 1
        elif d < -1e-12:
            loss += 1
        else:
            tie += 1
        byte_total += 1
        if abs(ru["bytes"] - u["bytes"]) <= 0 and abs(rg["bytes"] - g["bytes"]) <= 0:
            byte_match += 1
    out["strict_win_tie_loss"] = {"win": win, "tie": tie, "loss": loss}
    out["selected_row_byte_match"] = {"match": byte_match, "total": byte_total}
    out["gate_segment"] = gate.get("segment")
    return out


def main() -> int:
    pred, rows = load()
    results = [
        analyse(pred, rows, "gateA_u0_vs_greedy.json", "40k"),
        analyse(pred, rows, "gateA_20k.json", "20k"),
    ]
    for r in results:
        print(f"\n=== layer {r['layer']}（{r['frames']} 帧）===")
        print(f"  Δsoft_f1 均值 {r['delta_softf1_mean']:+.4f}   Δtp 均值 {r['delta_tp_mean']:+.3f}")
        print(f"  Pearson(Δsf, Δtp) {r['pearson_dsf_dtp']:+.3f}   Spearman {r['spearman_dsf_dtp']:+.3f}")
        print(f"  斜率 Δtp / Δsoft_f1 = {r['slope_tp_per_softf1']:+.3f}")
        print(f"  Δk 均值 {r['delta_k_mean']:+.2f}   Δbytes 均值 {r['delta_bytes_mean']:+.0f}")
        print(f"  Δsf>0 时：Δtp>0 {r['when_dsf_positive']['dtp_positive']} 帧 / =0 "
              f"{r['when_dsf_positive']['dtp_zero']} 帧 / <0 {r['when_dsf_positive']['dtp_negative']} 帧")
        print(f"  跨帧 Spearman(soft_f1, tp) = {r['corr_softf1_vs_tp_overall']:+.3f}")
        print(f"  帧内 Spearman(模型分, 真实 soft_f1) 中位 = {r['per_frame_spearman_pred_vs_softf1_median']:+.3f}")
        print(f"  greedy 在真实 soft_f1 上的百分位 = {r['greedy_true_pctile_mean']:.3f}；"
              f"模型 argmax 的百分位 = {r['top_pred_true_pctile_mean']:.3f}")
        st = r["strict_win_tie_loss"]
        print(f"  严格胜负（原始 soft_f1，不靠名次）：胜 {st['win']} / 平 {st['tie']} / 负 {st['loss']}")
        print(f"  选中行与 gateA 记录字节完全一致：{r['selected_row_byte_match']['match']}/{r['selected_row_byte_match']['total']}")
        print(f"  （旧的名次口径曾给 {r['frames_top_beats_greedy_in_truth']}/{r['frames_with_greedy']}，含平局误判）")
    path = os.path.join(RES, "diag_softf1_vs_tp.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print("\n写出", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
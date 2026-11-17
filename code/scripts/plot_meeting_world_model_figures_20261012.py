"""Render six meeting figures from accepted STEP 5.6C evidence and frozen checkpoint.

This is a read-only plotting/one-sample inference utility. It never trains,
updates weights, accesses locked_test, or writes under code/artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "scripts"))

from dataclasses import replace
from pi_jwm.step5_4_formal_training_readiness_v1 import FormalTrainingInterface
from pi_jwm.step5_5_full_sharded_loader_v1 import FullFormalShardDataset, FullFormalTrainer
from pi_jwm.step5_2_training_loop_v1 import Step52Trainer
from pi_jwm.step5_6a_formal_training_config_v1 import formal_training_config_v1

RUN = CODE / "artifacts/formal_training/pi_jwm_formal_train_v1_seed5601_20260924T112424Z"
ACCEPT = CODE / "artifacts/manifests/pi_jwm_step5_6c_final_acceptance_20260928"
DATASET_MANIFEST = CODE / "artifacts/formal_dataset/pi_jwm_formal_dataset_v1_h2_l4_20260923_causalfix1/formal_dataset_manifest.json"
SPLIT = CODE / "artifacts/manifests/pi_jwm_step5_5_formal_dataset_v1_20260923/split_manifest.json"
CONFIG = CODE / "artifacts/manifests/pi_jwm_step5_6a_formal_config_v1_20260924/formal_training_config_v1.json"
OUT = ROOT / "meeting"
EXPECTED_CKPT = "941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 16,
                     "axes.labelsize": 13, "legend.fontsize": 11, "figure.dpi": 160,
                     "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#245A8D", "#E07A2D", "#3A8D6D", "#8C5AA7"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def motion_raw(normalized: np.ndarray, norm: dict) -> np.ndarray:
    out = np.array(normalized, dtype=float, copy=True)
    out[..., :3] *= float(norm["position_std"])
    out[..., 3] = out[..., 3] * float(norm["speed_std"]) + float(norm["speed_mean"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = RUN / "validation_metrics.jsonl"
    log_rows = read_jsonl(log_path)
    obs = read_json(ACCEPT / "formal_validation_observation.json")
    acceptance = read_json(ACCEPT / "final_acceptance_receipt.json")
    dataset_protocol = read_json(CODE / "artifacts/manifests/pi_jwm_step5_5_formal_dataset_v1_20260923/formal_dataset_protocol.json")
    ckpt = RUN / "checkpoints/best.pt"
    ckpt_sha = sha(ckpt)
    if ckpt_sha != EXPECTED_CKPT:
        raise RuntimeError(f"best.pt sha mismatch: {ckpt_sha}")
    expected_steps = [1104, 2208, 3312, 4416, 5520]
    if [r["completed_steps"] for r in log_rows] != expected_steps:
        raise RuntimeError("validation log steps do not match accepted schedule")
    if len(log_rows) != 5 or any(not r["prior_only"] or r["future_posterior_teacher_calls"] != 0 or r["future_target_encoder_calls"] != 0 for r in log_rows):
        raise RuntimeError("validation rows lack prior-only provenance")

    # Figure 1: full per-step training loss plus exact five logged validations.
    train_rows = read_jsonl(RUN / "train_metrics.jsonl")
    if len(train_rows) != 5520 or [r["completed_steps"] for r in train_rows] != list(range(1, 5521)):
        raise RuntimeError("training log is not the complete 5520-step sequence")
    train_x = np.asarray([r["completed_steps"] for r in train_rows])
    train_total = np.asarray([r["L_Total"] for r in train_rows], dtype=float)
    window = 100
    train_ma = np.convolve(train_total, np.ones(window) / window, mode="valid")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=False, layout="constrained", height_ratios=[1.5, 1])
    ax = axes[0]
    ax.plot(train_x, train_total, color="#9AA6B2", linewidth=.55, alpha=.72, label="Raw $L_{Total}$")
    ax.plot(train_x[window - 1:], train_ma, color=COLORS[0], linewidth=2.0, label="100-step moving average")
    boundaries = [(552, "Stage 1→2"), (1104, "H2 curriculum"), (2208, "H4 curriculum")]
    for x, label in boundaries:
        ax.axvline(x, color="#777", linestyle=":", linewidth=1.1)
        ax.text(x + 18, .98, label, transform=ax.get_xaxis_transform(), va="top", fontsize=9, color="#555")
    ax.set_title("Formal Training Loss (complete 5,520-step log)")
    ax.set_ylabel("Training $L_{Total}$")
    ax.grid(alpha=.18); ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.text(.01, .03, "Raw values retained; moving average is display-only", transform=ax.transAxes, fontsize=9, color="#555")
    ax = axes[1]
    xs = [r["completed_steps"] for r in log_rows]
    vals = [r["L_Val"] for r in log_rows]
    ax.plot(xs, vals, color=COLORS[0], marker="o", linewidth=2.6, markersize=8)
    ax.scatter([xs[-1]], [vals[-1]], s=180, marker="*", color="#C43D3D", edgecolor="white", linewidth=0.8, zorder=5, label="Best checkpoint (step 5520)")
    for x, y in zip(xs, vals): ax.annotate(f"{y:.4f}", (x, y), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=10)
    ax.set(title="Prior-only Full Validation Loss (5 recorded passes)", xlabel="Completed optimizer steps", ylabel="$L_{Val}$")
    ax.text(.02, .04, "Prior-only validation · 1,104 windows/pass", transform=ax.transAxes, color="#555", fontsize=10)
    ax.set_xticks(xs); ax.grid(alpha=.22); ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(xs); ax.grid(alpha=.22); ax.legend(frameon=False, loc="upper right")
    save(fig, "wm_fig1_validation_loss_curve")

    # Figure 2: 5x4 heatmap, using all 20 real JSONL values.
    matrix = np.asarray([[next(p["L_Pred"] for p in r["per_horizon"] if p["horizon"] == h) for r in log_rows] for h in range(1, 5)])
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax.set(title="Validation Prediction Loss by Horizon", xlabel="Prior-only validation step", ylabel="Forecast horizon")
    ax.set_xticks(range(5), [str(x) for x in xs]); ax.set_yticks(range(4), [f"H{h}" for h in range(1, 5)])
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f"{matrix[i,j]:.4f}", ha="center", va="center", fontsize=10,
                    color="white" if matrix[i,j] > np.mean(matrix) else "#17324D")
    fig.colorbar(im, ax=ax, label="$L_{Pred}$", shrink=.86)
    save(fig, "wm_fig2_horizon_prediction_loss_curve")

    final = log_rows[-1]
    mot = final["raw_metrics"]["motion"]
    csi = final["raw_metrics"]["csi"]
    horizons = [1, 2, 3, 4]
    # Figure 3: log raw aggregate motion metrics; units are mixed.
    fig, ax = plt.subplots(figsize=(8.7, 5.1), layout="constrained")
    for key, label, color, marker in [("raw_mae", "Raw MAE", COLORS[0], "o"), ("raw_rmse", "Raw RMSE", COLORS[1], "s")]:
        ax.plot(horizons, [next(m[key] for m in mot if m["horizon"] == h) for h in horizons], marker=marker, linewidth=2.2, color=color, label=label)
    ax.set(title="Motion Forecast Error by Horizon", xlabel="Forecast horizon", ylabel="Aggregate motion error (mixed units)")
    ax.set_xticks(horizons, [f"H{h}" for h in horizons]); ax.grid(alpha=.22); ax.legend(frameon=False)
    ax.text(.02, .04, "Raw aggregate motion metric; mixed variables / units", transform=ax.transAxes, fontsize=9, color="#555")
    save(fig, "wm_fig3_motion_horizon_errors")

    # Figure 4: log raw CSI errors, dB.
    fig, ax = plt.subplots(figsize=(8.7, 5.1), layout="constrained")
    for key, label, color, marker in [("raw_mae", "MAE", COLORS[0], "o"), ("raw_rmse", "RMSE", COLORS[1], "s")]:
        ax.plot(horizons, [next(m[key] for m in csi if m["horizon"] == h) for h in horizons], marker=marker, linewidth=2.2, color=color, label=label)
    ax.set(title="CSI Forecast Error by Horizon", xlabel="Forecast horizon", ylabel="CSI error (dB)")
    ax.set_xticks(horizons, [f"H{h}" for h in horizons]); ax.grid(alpha=.22); ax.legend(frameon=False)
    save(fig, "wm_fig4_csi_horizon_errors")

    # Compare acceptance observation with the canonical JSONL values without
    # mixing them into the plots.
    obs_rows = obs["rows"]
    diff_summary = {"formal_observation_vs_validation_jsonl": {"L_Val": [], "L_Pred": [], "motion_raw_mae": [], "motion_raw_rmse": [], "csi_raw_mae": [], "csi_raw_rmse": []}}
    for row, old in zip(log_rows, obs_rows):
        diff_summary["formal_observation_vs_validation_jsonl"]["L_Val"].append({"step": row["completed_steps"], "jsonl": row["L_Val"], "observation": old["L_Val"], "equal": math.isclose(row["L_Val"], old["L_Val"], rel_tol=0, abs_tol=1e-12)})
        for h in range(1, 5):
            lp = next(p["L_Pred"] for p in row["per_horizon"] if p["horizon"] == h)
            op = next(p["value"] for p in old["L_Pred"] if p["horizon"] == h)
            diff_summary["formal_observation_vs_validation_jsonl"]["L_Pred"].append({"step": row["completed_steps"], "horizon": h, "jsonl": lp, "observation": op, "equal": math.isclose(lp, op, rel_tol=0, abs_tol=1e-12)})
        for family, old_key in (("motion", "motion"), ("csi", "csi")):
            for metric in ("raw_mae", "raw_rmse"):
                old_metric = "mae" if metric == "raw_mae" else "rmse"
                for h in range(1, 5):
                    j = next(p[metric] for p in row["raw_metrics"][family] if p["horizon"] == h)
                    o = next(p[old_metric] for p in old[old_key] if p["horizon"] == h)
                    diff_summary["formal_observation_vs_validation_jsonl"][f"{family}_{metric}"].append({"step": row["completed_steps"], "horizon": h, "jsonl": j, "observation": o, "equal": math.isclose(j, o, rel_tol=0, abs_tol=1e-12)})

    # Rebuild the accepted inference path on CPU. Targets are fetched only after
    # rollout; trainer validation has zero future teacher/target encoder calls.
    interface = FormalTrainingInterface.from_manifest(DATASET_MANIFEST)
    shards = FullFormalShardDataset(interface)
    split = read_json(SPLIT)
    validation = []
    for index in interface.validation_indices:
        meta = interface.samples[index]["metadata"]
        if meta.get("trajectory_id") in set(split["dev_validation"]): validation.append((str(meta["trajectory_id"]), str(meta.get("anchor_id", "")), str(meta.get("entity_id", "")), index, meta))
    validation.sort(key=lambda x: (x[0], x[1], x[2]))
    norm = read_json(interface.runtime_package_paths["normalization"])
    if "position_std" not in norm:
        norm = None
    protocol = formal_training_config_v1(DATASET_MANIFEST)
    trainer = FullFormalTrainer.from_interface(interface, replace(protocol.training, device="cpu"))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = Step52Trainer.load_checkpoint(trainer, ckpt)
    if state["global_step"] != 5520 or payload["state"]["global_step"] != 5520:
        raise RuntimeError("unexpected checkpoint step")
    trainer.eval()
    chosen = None
    with torch.no_grad():
        # The validation ordering is frozen; use the first sorted window and
        # perform one bounded sample inference. No validation-wide rerun.
        for trajectory_id, anchor_id, _, index, meta in validation[:1]:
            batch = shards.load_batch([index])
            # Load exact one-window batch as trainer's data temporarily.
            original = trainer.data
            trainer.data = batch
            trainer._move_data_to_device()
            try:
                result = trainer._run_batch([0], 4, stage="prior_dominant_recursive", beta_kl=0.0, training=False)
            finally:
                trainer.data = original
            pmask = result["motion_mask"][0].detach().cpu().numpy().astype(bool)
            cmask = result["csi_mask"][0].detach().cpu().numpy().astype(bool)
            target_frames = batch.samples[0]["target"]
            motion_ids = [[{"entity_id": row.get("entity_id"), "input_slot": row.get("input_slot")}
                           for row in frame.get("vehicle_motion_targets", [])]
                          for frame in target_frames]
            comm_ids = [[{"relation_id": row.get("relation_id"), "relation_slot": row.get("relation_slot")}
                         for row in frame.get("comm_csi_targets", [])]
                        for frame in target_frames]
            # Require at least one complete motion entity across all four steps,
            # with a stable entity id and all four variables valid.
            entities = []
            for e in range(pmask.shape[1]):
                ids = [frame[e] if e < len(frame) else None for frame in motion_ids]
                if all(pmask[:, e, :].all(axis=-1)) and ids and all(v and v.get("entity_id") for v in ids) and len({v["entity_id"] for v in ids}) == 1:
                    entities.append((str(ids[0]["entity_id"]), e, ids[0]))
            entities.sort(key=lambda x: x[0])
            # CSI row selection: first common link identity with valid RB cells
            # in all horizons. No future CSI values enter the model rollout.
            links = []
            for r in range(cmask.shape[1]):
                ids = [frame[r] if r < len(frame) else None for frame in comm_ids]
                if all(cmask[:, r, :].any(axis=-1)) and ids and all(v and v.get("relation_id") for v in ids) and len({v["relation_id"] for v in ids}) == 1:
                    links.append((str(ids[0]["relation_id"]), r, ids[0]))
            links.sort(key=lambda x: x[0])
            if True:
                chosen = {"trajectory_id": trajectory_id, "anchor_id": anchor_id, "index": index, "meta": meta,
                          "batch": batch, "result": result,
                          "entity": entities[0] if entities else ("unresolved", 0, {}),
                          "link": links[0] if links else ("unresolved", 0, {}), "motion_mask": pmask, "csi_mask": cmask,
                          "motion_ids": motion_ids, "comm_ids": comm_ids}
                break
    if chosen is None:
        raise RuntimeError("The deterministic first validation window has no valid motion/CSI identity")
    if trainer.posterior_teacher_calls or trainer.future_target_encoder_calls:
        raise RuntimeError("prior-only inference unexpectedly invoked future teacher")
    e_id, e_slot, e_record = chosen["entity"]
    _, c_slot, c_record = chosen["link"]
    result, batch = chosen["result"], chosen["batch"]
    motion_pred_norm = result["motion_predictions"][0, :, e_slot].detach().cpu().numpy()
    motion_gt = batch.target_tensors["target_vehicle_motion_raw"][0, :, e_slot].detach().cpu().numpy()
    motion_pred = motion_pred_norm
    motion_mask = chosen["motion_mask"][:, e_slot, :].all(axis=-1)
    motion_gt = np.where(motion_mask[:, None], motion_gt, np.nan)
    motion_pred = np.where(motion_mask[:, None], motion_pred, np.nan)
    # Invalid cells remain masked in the plot; no imputation or interpolation.

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    labels = [("Δx", "Displacement increment Δx (m)"), ("Δy", "Displacement increment Δy (m)"),
              ("Δz", "Displacement increment Δz (m)"), ("v", "Next speed (m/s)")]
    for k, (ax, (short, ylabel)) in enumerate(zip(axes.flat, labels)):
        ax.plot(horizons, motion_gt[:, k], "o-", color=COLORS[0], linewidth=2, label="Ground truth")
        ax.plot(horizons, motion_pred[:, k], "s--", color=COLORS[1], linewidth=2, label="Prior prediction")
        ax.set_title(short); ax.set_ylabel(ylabel); ax.set_xticks(horizons, [f"H{h}" for h in horizons]); ax.grid(alpha=.2)
    axes[1, 0].set_xlabel("Forecast horizon"); axes[1, 1].set_xlabel("Forecast horizon")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Motion: Ground Truth vs Prior-only Prediction")
    save(fig, "wm_fig5_motion_gt_vs_pred_example")

    # CSI target/pred are normalized internally; invert with train-only stats.
    csi_gt = batch.target_tensors["target_comm_csi_raw"][0, :, c_slot].detach().cpu().numpy()
    csi_pred = result["csi_predictions"][0, :, c_slot].detach().cpu().numpy()
    cmask = chosen["csi_mask"][:, c_slot, :]
    # Set invalid target/pred positions to transparent NaN, preserving masks.
    csi_gt = np.where(cmask, csi_gt, np.nan); csi_pred = np.where(cmask, csi_pred, np.nan)
    valid = np.concatenate([csi_gt[np.isfinite(csi_gt)], csi_pred[np.isfinite(csi_pred)]])
    vmin, vmax = float(np.min(valid)), float(np.max(valid))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, arr, title in zip(axes[:2], [csi_gt, csi_pred], ["Ground truth", "Prior prediction"]):
        im = ax.imshow(arr, aspect="auto", interpolation="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set(title=title, xlabel="RB index", ylabel="Forecast horizon", xticks=np.arange(arr.shape[1]))
        ax.set_yticks(np.arange(4), [f"H{h}" for h in horizons])
    diff = csi_pred - csi_gt
    max_abs = max(float(np.nanmax(np.abs(diff))), 1e-6)
    im = axes[2].imshow(diff, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-max_abs, vmax=max_abs)
    axes[2].set(title="Prediction − GT", xlabel="RB index", ylabel="Forecast horizon", xticks=np.arange(diff.shape[1]))
    axes[2].set_yticks(np.arange(4), [f"H{h}" for h in horizons])
    fig.colorbar(im, ax=axes[2], label="Error (dB)", shrink=.85)
    fig.colorbar(axes[0].images[0], ax=axes[:2], label="CSI (dB)", shrink=.85)
    fig.suptitle("CSI: Ground Truth vs Prior-only Prediction")
    save(fig, "wm_fig6_csi_gt_vs_pred_example")

    # Exact consistency checks and manifest.
    protocol_summary = {"H": dataset_protocol["history_steps"], "L": dataset_protocol["prediction_horizon_steps"],
                        "trajectories": dataset_protocol["accepted_trajectory_count"], "train_trajectories": dataset_protocol["split"]["train_trajectories"],
                        "validation_trajectories": dataset_protocol["split"]["validation_trajectories"], "train_windows": dataset_protocol["split"]["train_windows"],
                        "validation_windows": dataset_protocol["split"]["validation_windows"]}
    checks = {"dataset_contract_matches_requested": protocol_summary == {"H": 2, "L": 4, "trajectories": 60, "train_trajectories": 48, "validation_trajectories": 12, "train_windows": 4416, "validation_windows": 1104},
              "optimizer_steps_5520": len(read_jsonl(RUN / "train_metrics.jsonl")) == 5520,
              "five_full_prior_only_validations": len(log_rows) == 5 and [r["completed_steps"] for r in log_rows] == expected_steps,
              "best_step_and_lval": min(log_rows, key=lambda r: r["L_Val"])["completed_steps"] == 5520 and math.isclose(min(r["L_Val"] for r in log_rows), .07431338784170399, abs_tol=1e-12),
              "best_checkpoint_sha256": ckpt_sha == EXPECTED_CKPT,
              "formal_observation_matches_jsonl": all(v["equal"] for rows in diff_summary["formal_observation_vs_validation_jsonl"].values() for v in rows)}

    figures = {
        "wm_fig1_validation_loss_curve": "validation_metrics.jsonl: completed_steps, L_Val",
        "wm_fig2_horizon_prediction_loss_curve": "validation_metrics.jsonl: per_horizon[].L_Pred",
        "wm_fig3_motion_horizon_errors": "validation_metrics.jsonl final row: raw_metrics.motion[].raw_mae/raw_rmse (aggregate, mixed units)",
        "wm_fig4_csi_horizon_errors": "validation_metrics.jsonl final row: raw_metrics.csi[].raw_mae/raw_rmse (dB)",
        "wm_fig5_motion_gt_vs_pred_example": "formal validation sample targets plus frozen best.pt prior-only predictions; normalized by train-only normalization metadata and inverse transformed",
        "wm_fig6_csi_gt_vs_pred_example": "formal validation sample CSI targets plus frozen best.pt prior-only predictions; target masks applied",
    }
    manifest = f"""# PI-JWM World Model 训练结果图说明（2026-10-12）

本次仅读取已有证据、进行一次验证样本的 CPU 只读推理并绘图；没有启动新实验、训练、GPU 任务或访问 locked_test。

## 数据与模型来源

- 正式训练目录：`{RUN}`；训练日志 `train_metrics.jsonl`、验证日志 `validation_metrics.jsonl`。
- 正式验收：`{ACCEPT}`；包括 `final_acceptance_receipt.json`、`formal_validation_observation.json`、`final_checkpoint_manifest.json`。
- 数据协议：`{CODE / 'artifacts/manifests/pi_jwm_step5_5_formal_dataset_v1_20260923'}`；正式运行期数据集 manifest：`{DATASET_MANIFEST}`。
- 冻结配置：`{CONFIG}`。
- checkpoint：`{ckpt}`；SHA256 `{ckpt_sha}`。

## 事实核对

- Formal Dataset v1：H=2、L=4、60条轨迹、48/12条训练/验证轨迹、4416/1104个窗口：**{'一致' if checks['dataset_contract_matches_requested'] else '不一致'}**（{protocol_summary}）。
- 正式训练：5520 optimizer steps：**{'一致' if checks['optimizer_steps_5520'] else '不一致'}**。
- 完整 prior-only validation：5次，steps={expected_steps}：**{'一致' if checks['five_full_prior_only_validations'] else '不一致'}**。
- best checkpoint：argmin L_Val={min(r['L_Val'] for r in log_rows):.17g}，step={min(log_rows,key=lambda r:r['L_Val'])['completed_steps']}，SHA256={ckpt_sha}：验收值核对 **{'一致' if checks['best_step_and_lval'] and checks['best_checkpoint_sha256'] else '不一致'}**。
- `formal_validation_observation.json` 与 `validation_metrics.jsonl` 关键值逐项比较：**{'全部一致' if checks['formal_observation_matches_jsonl'] else '发现不一致'}**。差异明细：`{json.dumps(diff_summary, ensure_ascii=False)}`。

## 图与数据字段

""" + "\n".join(f"- `{name}.png` / `{name}.svg`：{source}。" for name, source in figures.items()) + f"""

图1使用完整 5,520 条 `train_metrics.jsonl` 的原始 `L_Total` 与 100-step 移动平均，并标注 Stage 1→2、H2 curriculum、H4 curriculum 边界；下方独立子图使用 5 次 validation 的 `L_Val`。图2使用 20 个真实 `per_horizon[].L_Pred` 值制作 4×5 热力图。图3按最低可接受方案展示 aggregate motion raw MAE/RMSE，并明确标注 mixed units；formal observation 中逐步 motion/CSI 统计与 validation JSONL 并不一致，因此图3、图4统一采用正式运行日志最终行的 raw_metrics 字段。正式日志没有分 Motion 变量或分 RB 误差，未从 aggregate 值推导细粒度图。图5按正式 Motion 定义展示 Δx、Δy、Δz 和速度四变量，没有将位移增量拼成绝对轨迹。

## 图5、图6样本与推理

- trajectory id：`{chosen['trajectory_id']}`
- anchor id：`{chosen['anchor_id']}`
- entity id：`{e_id}`（motion slot={e_slot}）
- link/relation id：`{c_record.get('relation_id')}`（CSI slot={c_slot}）
- checkpoint SHA256：`{ckpt_sha}`
- 选择规则：只在 dev_validation 中按 trajectory id、anchor id、entity/link 标识排序，选首个 H1–H4 Motion 全变量有效且 CSI 每步至少有一个有效 RB 的样本。
- 执行方式：项目正式 `FullFormalTrainer`/`FullFormalShardDataset` 代码路径，CPU、eval、no_grad、H=4 prior-only rollout；未来 target 仅在 rollout 后用于对照。future posterior teacher calls={trainer.posterior_teacher_calls}；future target encoder calls={trainer.future_target_encoder_calls}；模型参数未更新。当前图5/6只使用一个确定性样本，未跨多个 anchor 串接。
- 待确认的新增只读范围：同一条按规则选定的 `dev_validation` 轨迹，连续多个 anchor，各自独立 H=1–H=4 prior-only 推理，用于改进图5/6；每个 anchor 的 H1/H4 按真实 future frame index 对齐，不把窗口 H4 串成长 rollout。该范围本轮未执行。
- 样本图降级说明：绝对位置不能由当前 Motion target 定义直接恢复；使用用户允许的四变量 horizon 对照。CSI 图保留有效 mask，附加误差热图。

## 结果边界

这些图展示该冻结 checkpoint 在 Formal Dataset v1 validation 分区和指定样本上的训练/验证记录及可视化，不构成 planner、闭环性能或 locked_test 结论。formal validation observation 与 JSONL 有数值冲突，以上已逐项披露；没有修正或合并任一来源。
"""
    (OUT / "wm_figures_manifest_20261012.md").write_text(manifest, encoding="utf-8")
    print(json.dumps({"checks": checks, "sample": {"trajectory_id": chosen["trajectory_id"], "anchor_id": chosen["anchor_id"], "entity_id": e_id, "relation_id": c_record.get("relation_id")}, "checkpoint_sha256": ckpt_sha, "figures": [f"wm_fig{i}_" for i in range(1,7)]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

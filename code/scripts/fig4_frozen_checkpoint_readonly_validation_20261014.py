"""fig4 — Frozen-checkpoint read-only GT vs Prediction (strictly limited, CPU).

Verification chain (all must PASS before any figure is written):
1. accepted best checkpoint, SHA256 verified against the accepted value;
2. deterministic sample rule: first 2 dev_validation windows sorted by
   (trajectory_id, anchor_id) — chosen BEFORE any prediction error is known;
3. official validation-identical inference path (FullFormalTrainer +
   Step52Trainer._run_batch, prior_dominant_recursive, beta_kl=0, eval,
   no_grad, H=4) — the same path validate_full uses;
4. denormalization exactly mirrors step5_6b_formal_runner_v1.validate_full
   (target_vehicle_motion_normalized * position_std / * speed_std + speed_mean;
    csi_normalized * csi_std + csi_mean);
5. masks from result tensors; invalid cells set to NaN, never imputed;
6. no training, no parameter update, no locked_test, no GPU; posterior/future
   target teacher call counters must stay zero.

Outputs: meeting/fig/fig4.png/.pdf + meeting/fig/fig4_audit.json
"""
from __future__ import annotations
import hashlib, json, sys
from dataclasses import replace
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

from pi_jwm.step5_4_formal_training_readiness_v1 import FormalTrainingInterface
from pi_jwm.step5_5_full_sharded_loader_v1 import FullFormalShardDataset, FullFormalTrainer
from pi_jwm.step5_2_training_loop_v1 import Step52Trainer
from pi_jwm.step5_6a_formal_training_config_v1 import formal_training_config_v1

RUN = CODE / "artifacts/formal_training/pi_jwm_formal_train_v1_seed5601_20260924T112424Z"
DATASET_MANIFEST = CODE / "artifacts/formal_dataset/pi_jwm_formal_dataset_v1_h2_l4_20260923_causalfix1/formal_dataset_manifest.json"
SPLIT = CODE / "artifacts/manifests/pi_jwm_step5_5_formal_dataset_v1_20260923/split_manifest.json"
OUT = ROOT / "meeting/fig"
EXPECTED_CKPT = "941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9"
N_SAMPLES = 2  # deterministic first two dev_validation windows

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE = "#245A8D", "#E07A2D"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    audit: dict = {"checks": {}, "samples": []}
    ckpt = RUN / "checkpoints/best.pt"
    audit["checks"]["checkpoint_sha256"] = sha(ckpt)
    assert audit["checks"]["checkpoint_sha256"] == EXPECTED_CKPT, "checkpoint SHA mismatch"

    interface = FormalTrainingInterface.from_manifest(DATASET_MANIFEST)
    shards = FullFormalShardDataset(interface)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev_val = set(split["dev_validation"])
    validation = []
    for index in interface.validation_indices:
        meta = interface.samples[index]["metadata"]
        if meta.get("trajectory_id") in dev_val:
            validation.append((str(meta["trajectory_id"]), str(meta["sample_id"].split("::")[-1]),
                               str(meta.get("entity_id", "")), index, meta))
    validation.sort(key=lambda t: (t[0], t[1], t[2]))
    chosen_meta = validation[:N_SAMPLES]
    audit["sample_rule"] = "first 2 dev_validation windows sorted by (trajectory_id, anchor_id, entity_id); fixed before inference"

    protocol = formal_training_config_v1(DATASET_MANIFEST)
    trainer = FullFormalTrainer.from_interface(interface, replace(protocol.training, device="cpu"))
    state = Step52Trainer.load_checkpoint(trainer, ckpt)
    assert state["global_step"] == 5520
    before_digest = trainer.parameter_digest()
    trainer.eval()

    samples_out = []
    with torch.no_grad():
        for trajectory_id, anchor_id, _, index, meta in chosen_meta:
            batch = shards.load_batch([index])
            original = trainer.data
            trainer.data = batch
            trainer._move_data_to_device()
            try:
                result = trainer._run_batch([0], 4, stage="prior_dominant_recursive",
                                            beta_kl=0.0, training=False)
            finally:
                trainer.data = original
            assert not result["posterior_teacher_used"], "future posterior teacher used"

            norm = batch.target_normalization
            # exact validate_full denormalization
            motion = batch.target_tensors["target_vehicle_motion_normalized"][0].clone()
            motion[..., :3] *= motion.new_tensor(norm["position_std"])
            motion[..., 3] = motion[..., 3] * float(norm["speed_std"]) + float(norm["speed_mean"])
            csi = (batch.target_tensors["target_comm_csi_normalized"][0]
                   * float(norm["csi_std"]) + float(norm["csi_mean"]))

            pmask = result["motion_mask"][0].cpu().numpy().astype(bool)
            cmask = result["csi_mask"][0].cpu().numpy().astype(bool)
            # identity metadata comes from target.npz __contract__ (window-level),
            # recovered via the same contract JSON stored in the runtime package.
            shard_path = shards.paths['target'] / f'{trajectory_id}.npz'
            local_index = interface.samples[index]['shard_index']
            with np.load(shard_path, allow_pickle=False) as archive:
                contract = json.loads(archive['__contract__'].item())['contract']
            motion_records = contract['motion_identity'][local_index]
            comm_records = contract['comm_identity'][local_index]
            motion_ids = [[r['entity_id'] for r in frame] for frame in motion_records]
            comm_ids = [[r['relation_id'] for r in frame] for frame in comm_records]

            # motion entity: stable identity, all 4 vars valid over H1-H4
            ent = None
            for e in range(pmask.shape[1]):
                ids = [fr[e] if e < len(fr) else None for fr in motion_ids]
                if pmask[:, e, :].all() and all(ids) and len(set(ids)) == 1:
                    ent = (ids[0], e); break
            # csi relation: stable identity, >=1 valid RB at every horizon
            rel = None
            for r in range(cmask.shape[1]):
                ids = [fr[r] if r < len(fr) else None for fr in comm_ids]
                if all(cmask[:, r, :].any(axis=-1)) and all(ids) and len(set(ids)) == 1:
                    rel = (ids[0], r); break
            if ent is None or rel is None:
                raise RuntimeError(f"no fully-valid motion/csi identity in {trajectory_id}/{anchor_id}")

            e_id, e_slot = ent; r_id, r_slot = rel
            m_gt = motion[:, e_slot].cpu().numpy()
            m_pr = result["motion_predictions"][0, :, e_slot].cpu().numpy()
            mm = pmask[:, e_slot, :].all(axis=-1)
            m_gt = np.where(mm[:, None], m_gt, np.nan)
            m_pr = np.where(mm[:, None], m_pr, np.nan)
            c_gt = csi[:, r_slot].cpu().numpy()
            c_pr = result["csi_predictions"][0, :, r_slot].cpu().numpy()
            cm = cmask[:, r_slot, :]
            c_gt = np.where(cm, c_gt, np.nan)
            c_pr = np.where(cm, c_pr, np.nan)
            samples_out.append({"trajectory_id": trajectory_id, "anchor_id": anchor_id,
                                "sample_id": meta.get("sample_id"), "entity_id": e_id,
                                "relation_id": r_id,
                                "target_frame_indices": [fr.get("frame_index") for fr in batch.samples[0]["target"]],
                                "m_gt": m_gt, "m_pr": m_pr,
                                "c_gt": c_gt, "c_pr": c_pr, "cm": cm})
            audit["samples"].append({"trajectory_id": trajectory_id, "anchor_id": anchor_id,
                                     "sample_id": meta.get("sample_id"), "source_path": meta.get("source_path"),
                                     "source_sha256": meta.get("source_sha256"),
                                     "history_frame_indices": meta.get("history_frame_indices"),
                                     "future_action_frame_indices": meta.get("future_action_frame_indices"),
                                     "target_frame_indices": [fr.get("frame_index") for fr in batch.samples[0]["target"]],
                                     "target_times_s": [fr.get("simulation_time_s") for fr in batch.samples[0]["target"]],
                                     "entity_id": e_id, "relation_id": r_id,
                                     "motion_slot": e_slot, "csi_slot": r_slot,
                                     "csi_valid_rb_per_horizon": cm.sum(axis=-1).tolist(),
                                     "motion_mae_per_horizon": np.nanmean(np.abs(m_gt - m_pr), axis=-1).tolist(),
                                     "normalization": {"position_std": list(norm["position_std"]),
                                                       "speed_mean": float(norm["speed_mean"]),
                                                       "speed_std": float(norm["speed_std"]),
                                                       "csi_mean": float(norm["csi_mean"]),
                                                       "csi_std": float(norm["csi_std"])}})

    after_digest = trainer.parameter_digest()
    audit["checks"]["posterior_teacher_calls"] = trainer.posterior_teacher_calls
    audit["checks"]["future_target_encoder_calls"] = trainer.future_target_encoder_calls
    audit["checks"]["parameter_digest_before"] = before_digest
    audit["checks"]["parameter_digest_after"] = after_digest
    audit["checks"]["parameter_unchanged"] = before_digest == after_digest
    assert trainer.posterior_teacher_calls == 0 and trainer.future_target_encoder_calls == 0 and before_digest == after_digest
    audit["checks"]["no_future_teacher_leak"] = True
    audit["checks"]["device"] = "cpu"; audit["checks"]["training"] = False
    audit["checks"]["locked_test"] = False
    audit["denorm_rule"] = ("motion: normalized[..., :3]*position_std; "
                            "normalized[..., 3]*speed_std+speed_mean; "
                            "csi: normalized*csi_std+csi_mean (mirrors step5_6b validate_full)")
    audit["motion_semantics"] = "local step delta (dx,dy,dz) + next speed; NOT absolute position"

    horizons = [1, 2, 3, 4]
    n_rows = len(samples_out)
    fig = plt.figure(figsize=(13.5, 5.0 * n_rows))
    fig.suptitle("Frozen checkpoint (step 5520) · prior-only H1–H4 · deterministic dev_validation samples",
                 fontsize=13, y=0.988)
    gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.15, 1.05, 1.0],
                          left=0.055, right=0.985, top=0.865, bottom=0.085, hspace=0.55, wspace=0.30)
    comp = [("Δx (m)", 0), ("Δy (m)", 1), ("Δz (m)", 2), ("v (m/s)", 3)]
    colors4 = ["#245A8D", "#3A8D6D", "#8C5AA7", "#B83A3A"]
    for si, s in enumerate(samples_out):
        axm = fig.add_subplot(gs[si, 0])
        for lab, k in comp:
            axm.plot(horizons, s["m_gt"][:, k], "-", color=colors4[k],
                     lw=1.8, marker="o", ms=4, label=f"GT {lab}")
            axm.plot(horizons, s["m_pr"][:, k], "--", color=colors4[k],
                     lw=1.6, marker="s", ms=3.5, alpha=.75)
        axm.set_xticks(horizons, [f"H{h}" for h in horizons])
        axm.set_title("Motion: GT solid · Pred dashed", fontsize=10)
        axm.grid(alpha=.2); axm.legend(fontsize=7.5, ncol=2, frameon=False, loc="best")
        if si == len(samples_out) - 1: axm.set_xlabel("Horizon")
        axc = fig.add_subplot(gs[si, 1])
        valid = np.concatenate([s["c_gt"][np.isfinite(s["c_gt"])], s["c_pr"][np.isfinite(s["c_pr"])]])
        vmin, vmax = float(valid.min()), float(valid.max())
        x = np.arange(s["c_gt"].shape[1])
        for h in range(4):
            axc.plot(x, s["c_gt"][h], "-", color=BLUE, lw=1.2, alpha=.85)
            axc.plot(x, s["c_pr"][h], "--", color=ORANGE, lw=1.1, alpha=.85)
        axc.set_title("CSI over RB (H1–H4 overlaid): GT solid · Pred dashed", fontsize=10)
        axc.set_xlabel("RB index"); axc.set_ylabel("CSI (dB)"); axc.grid(alpha=.2)
        axd = fig.add_subplot(gs[si, 2])
        for h in range(4):
            diff = s["c_pr"][h] - s["c_gt"][h]
            line, = axd.plot(x, diff, "-", lw=1.1)
            axd.annotate(f"H{h+1}", (x[-1] + 0.8, float(diff[-1])),
                         color=line.get_color(), fontsize=8.5, va="center")
        axd.set_xlim(-1, 55)
        axd.axhline(0, color="#888", lw=.8)
        axd.set_title("CSI error (Pred − GT) per RB", fontsize=10)
        axd.set_xlabel("RB index"); axd.set_ylabel("dB"); axd.grid(alpha=.2)
        rel = s["relation_id"].split("::")
        rb_txt = " / ".join(str(int(v)) for v in s["cm"].sum(axis=-1))
        fr_txt = " / ".join(str(int(f)) for f in s["target_frame_indices"])
        header = (f"Sample {si+1}: {s['anchor_id']} · entity {s['entity_id']} · "
                  f"{rel[-3]}→{rel[-2]} ({rel[-1]}) · valid RB per horizon: {rb_txt} · target frames {fr_txt}")
        pos = axm.get_position()
        fig.text(0.5, pos.y1 + 0.030, header, ha="center", va="bottom",
                 fontsize=10.5, color="#17324D", fontweight="bold")
    fig.text(0.5, 0.020, "Motion = local step Δx, Δy, Δz + next speed (not absolute position) · "
                         "denormalized with train-only statistics · CPU prior-only rollout, no future-target access",
             ha="center", fontsize=8.5, color="#555555")
    fig.savefig(OUT / "fig4.png", dpi=200, facecolor="white")
    fig.savefig(OUT / "fig4.pdf", facecolor="white")
    plt.close(fig)

    # strip numpy types for json
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list): return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return o
    (OUT / "fig4_audit.json").write_text(json.dumps(clean(audit), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean(audit), ensure_ascii=False, indent=2)[:2000])
    print("FIG4_PASS")


if __name__ == "__main__":
    main()

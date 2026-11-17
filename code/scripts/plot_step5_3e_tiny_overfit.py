"""Render the STEP 5.3E CPU tiny-overfit result for presentation slides."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT
    / "code/artifacts/protocols/"
    / "pi_jwm_step5_3e_csi_train_mean_bias_formalization_v1_20260922/"
    / "acceptance_receipt.json"
)
OUTPUT = ROOT / "code/artifacts/figures/step5_3e_tiny_overfit_20260923"

# Display precision and values requested by the researcher. The receipt check below
# ensures these labels still correspond to the recorded experiment.
ROWS = (
    ("H1 Motion", "h1", "L_Mot", 84.08, "0.0014188", "0.0002258"),
    ("H1 CSI", "h1", "L_CSI", 87.15, "1.09349", "0.14052"),
    ("H2 Motion", "h2", "L_Mot", 92.41, "0.0029511", "0.0002239"),
    ("H2 CSI", "h2", "L_CSI", 85.21, "1.10400", "0.16332"),
)


def main() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert receipt["tiny_overfit_verdict"] == "TINY_OVERFIT_GO"
    assert receipt["forbidden_scope"]["gpu"] is False
    assert receipt["forbidden_scope"]["locked_test"] is False
    for _, horizon, family, reduction, before, after in ROWS:
        item = receipt["tiny_overfit"][horizon][family]
        assert f"{100 * item['relative_drop']:.2f}" == f"{reduction:.2f}"
        assert f"{item['initial']:.{len(before.split('.')[1])}f}" == before
        assert f"{item['final']:.{len(after.split('.')[1])}f}" == after

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
    ax = fig.add_axes((0.12, 0.315, 0.82, 0.53))
    x = list(range(4))
    colors = ["#426B9A", "#5D88A7", "#426B9A", "#5D88A7"]
    bars = ax.bar(
        x,
        [row[3] for row in ROWS],
        width=0.56,
        color=colors,
        edgecolor="none",
        zorder=3,
    )
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(x, [row[0] for row in ROWS])
    ax.tick_params(axis="x", length=0, pad=11, labelsize=12)
    ax.tick_params(axis="y", length=0, labelsize=11, colors="#425466")
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Normalized MSE Reduction (%)", fontsize=13, labelpad=16)
    ax.grid(axis="y", color="#DDE4EB", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9EACB9")
    for bar, row in zip(bars, ROWS):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row[3] + 1.5,
            f"{row[3]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="semibold",
            color="#1B3148",
        )

    fig.text(
        0.5,
        0.94,
        "Tiny-Overfit Learnability Verification",
        ha="center",
        va="center",
        fontsize=19,
        fontweight="semibold",
        color="#172B42",
    )
    fig.text(
        0.12,
        0.245,
        "Normalized MSE (Before → After)",
        ha="left",
        fontsize=11,
        fontweight="semibold",
        color="#34495E",
    )
    for index, row in enumerate(ROWS):
        left = 0.12 + index * 0.215
        fig.text(left, 0.200, row[0], ha="left", fontsize=10, color="#56697C")
        fig.text(
            left,
            0.164,
            f"{row[4]} → {row[5]}",
            ha="left",
            fontsize=10.5,
            color="#1B3148",
        )
    fig.add_artist(
        plt.Line2D([0.12, 0.94], [0.128, 0.128], transform=fig.transFigure,
                   color="#DDE4EB", linewidth=0.8)
    )
    fig.text(
        0.12,
        0.077,
        "CPU development tiny subset, 200 optimization steps; only demonstrates learnability, not formal generalization performance.",
        ha="left",
        va="center",
        fontsize=10.3,
        color="#526477",
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"tiny_overfit_learnability.{suffix}", dpi=300,
                    facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

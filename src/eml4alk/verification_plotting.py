"""Plot numerical comparisons using the manuscript's shared style."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .plotting import _save
from .publication_style import figure_size


def plot_comparison(directory):
    directory = Path(directory)
    baseline = pd.read_csv(directory / "baseline_comparison.csv.gz")
    control = pd.read_csv(directory / "control_comparison.csv.gz")
    strong = pd.read_csv(directory / "strong_comparison.csv.gz")
    swaps = pd.read_csv(directory / "swaps_comparison.csv.gz")
    fig, axs = plt.subplots(2, 2, figsize=figure_size(180, 138))
    fig.subplots_adjust(
        left=0.10, right=0.97, bottom=0.12, top=0.94, wspace=0.40, hspace=0.65
    )
    for j, signal in enumerate(["pAKT", "pERK"]):
        a = baseline[f"mean_{signal}_previous"]
        d = 100 * (baseline[f"mean_{signal}_rerun"] / a - 1)
        axs[0, 0].scatter(
            j + np.linspace(-0.13, 0.13, len(d)), d, s=3, alpha=0.3, edgecolors="none"
        )
    axs[0, 0].axhline(0, color=".5", lw=0.5)
    axs[0, 0].set_xticks([0, 1], ["pAKT", "pERK"])
    axs[0, 0].set(
        ylabel="Change in time-mean signal (%)",
        title="A  Baseline signal precision",
        xlabel="Observable; all fits and contexts",
    )
    for j, signal in enumerate(["pAKT", "pERK"]):
        d = control[f"log_control_coefficient_{signal}_difference"]
        axs[0, 1].scatter(
            j + np.linspace(-0.13, 0.13, len(d)), d, s=2, alpha=0.25, edgecolors="none"
        )
    axs[0, 1].axhline(0, color=".5", lw=0.5)
    axs[0, 1].set_xticks([0, 1], ["pAKT", "pERK"])
    axs[0, 1].set(
        ylabel="Rerun minus previous control coefficient",
        title="B  Reaction-control precision",
        xlabel="Observable; all 41 reactions",
    )
    for j, (d, col) in enumerate(
        [
            (strong, "finite_log_response_pAKT_difference"),
            (strong, "finite_log_response_pERK_difference"),
            (swaps, "mean_pAKT_difference"),
            (swaps, "mean_pERK_difference"),
        ]
    ):
        axs[1, 0].scatter(j, float(d[col].abs().max()), s=20, color="#377eb8")
    axs[1, 0].set_xticks(
        range(4), ["Strong\npAKT", "Strong\npERK", "Swaps\npAKT", "Swaps\npERK"]
    )
    axs[1, 0].set(
        ylabel="Maximum absolute difference",
        title="C  Analyses already using stricter settings",
        ylim=(-1e-12, 1e-12),
    )
    axs[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axs[1, 1].scatter(
        baseline.viability_percent_previous,
        baseline.viability_percent_difference,
        s=5,
        alpha=0.4,
        edgecolors="none",
        color="#377eb8",
    )
    axs[1, 1].axhline(0, color=".5", lw=0.5)
    axs[1, 1].set(
        xlabel="Previous virtual-intervention viability score (%)",
        ylabel="Rerun minus previous (percentage points)",
        title="D  Unbounded readout can amplify differences",
    )
    _save(fig, directory / "numerical_precision_comparison", ("png", "pdf", "svg"), 300)
    ranks = pd.read_csv(directory / "pair_ranking_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=figure_size(180, 78))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.32, top=0.87, wspace=0.34)
    labels = [
        f"{100 * (1 - r.remaining_activity):.0f}% | {r.variant} | {r.scenario}"
        for r in ranks.itertuples()
    ]
    axs[0].scatter(
        range(len(ranks)), ranks.changed_fit_level_ranks, s=15, color="#377eb8"
    )
    axs[0].set(
        ylim=(-0.5, 1),
        ylabel="Number of changed per-fit ranks",
        title="Matched historical drug-pair conditions",
    )
    axs[1].scatter(range(len(ranks)), ranks.top10_overlap, s=15, color="#377eb8")
    axs[1].set(
        ylim=(0, 11),
        ylabel="Shared pairs among the top 10",
        title="Ensemble mean-rank leaders",
    )
    for ax in axs:
        ax.set_xticks(range(len(ranks)), range(1, len(ranks) + 1))
        ax.set_xlabel("Variant–background–strength comparison")
    fig.text(
        0.10,
        0.05,
        "16 comparisons: V1/V3 × four backgrounds × 50%/10% pair inhibition.\n80% pair inhibition has no matching historical grid entry.",
        fontsize=6,
    )
    _save(fig, directory / "drug_pair_rank_comparison", ("png", "pdf", "svg"), 300)
    pd.DataFrame({"comparison": range(1, len(labels) + 1), "condition": labels}).to_csv(
        directory / "drug_pair_plot_conditions.csv", index=False
    )

"""Render each model's pathway comparisons from its saved numerical tables."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from .pathway_analysis import ALL_SETTINGS, GAIN_STRENGTHS, STRENGTHS
from .plotting import _save
from .publication_style import (
    FONT, FULL_WIDTH, PATHWAY_COLORS, RC, TARGET_COLORS, add_panel_label, figure_size,
)


# Use identical horizontal geometry for the two independently exported Fig. 7 panels.
FIG7_LAYOUT = dict(left=.12, right=.985, wspace=.055)
FIG7_X_AXIS = dict(xlim=(3, 97), xticks=[10, 50, 80])
FIG7_Y_LABEL_X = -.095


def _black_frame(axis: plt.Axes) -> None:
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("black")
        spine.set_linewidth(RC["axes.linewidth"])


def _plot_pair_preference(
    data: pd.DataFrame, figures_dir: Path, formats: Sequence[str], model_name: str,
) -> None:
    figure, panels = plt.subplots(
        2, 2, sharex=True, sharey="row", figsize=figure_size(FULL_WIDTH, 102),
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    figure.subplots_adjust(**FIG7_LAYOUT, top=.91, bottom=.13, hspace=.20)
    first_example = "fit_seed007" if model_name == "hill" else "fit_seed006"
    examples = {first_example: "#2674ac", "fit_seed016": "#cf6a25", "fit_seed014": "#875c9b"}
    for column, variant in enumerate(("V1", "V3")):
        values = data[data.variant == variant].pivot(
            index="inhibition_strength", columns="fit_id", values="score_min"
        ).sort_index()
        if not np.array_equal(values.index, STRENGTHS) or not np.isfinite(values).all().all():
            raise ValueError(f"Incomplete pathway preference curves for {variant}.")
        percent = 100 * values.index
        upper, lower = panels[:, column]
        upper.plot(percent, values.drop(columns=list(examples), errors="ignore"), color="#77838b", alpha=.78, lw=.55)
        for fit_id, color in examples.items():
            if fit_id in values:
                upper.plot(percent, values[fit_id], color=color, lw=1.3, zorder=3)
        upper.axhline(0, color="black", linestyle="--", lw=.65)
        upper.set_title(variant, weight="bold")
        lower.plot(percent, 100 * values.gt(0).mean(axis=1), ".-", color="#303a44", lw=.9, ms=3)
        lower.set(ylim=(-4, 104), yticks=[0, 50, 100], **FIG7_X_AXIS)
        lower.set_xlabel("Inhibition of each target (%)")
        for axis in (upper, lower):
            _black_frame(axis)
    if model_name == "hill" and data["score_min"].between(-320, 250).all():
        panels[0, 0].set_ylim(-320, 250)
    panels[0, 0].set_ylabel("Difference in predicted viability (pp)\nbest EA − best EE")
    panels[1, 0].set_ylabel("Fits favoring EE (%)")
    for axis in panels[:, 0]:
        axis.yaxis.set_label_coords(FIG7_Y_LABEL_X, .5)
    add_panel_label(figure, "A")
    _save(figure, figures_dir / "Figure7A_pair_preference", formats, 350)


def _plot_target_effects(summary: pd.DataFrame, figures_dir: Path, formats: Sequence[str]) -> None:
    ref = summary.set_index(["variant", "stage", "branch", "strength_percent"])
    if not ref.index.is_unique:
        raise ValueError("Target-effect summary contains duplicate conditions.")
    pathways = {"erk": "RAS/ERK", "akt": "PI3K/AKT"}
    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=figure_size(FULL_WIDTH, 102))
    figure.subplots_adjust(**FIG7_LAYOUT, top=.915, bottom=.132, hspace=.21)
    strengths = [round(100 * value) for value in GAIN_STRENGTHS]
    handles = [
        Line2D([], [], color=PATHWAY_COLORS[path], label=f"{path} target", lw=1.1, marker="o", ms=3.2)
        for path in pathways.values()
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False, ncol=1, handlelength=2.3)
    for row, stage in enumerate(("single", "additional")):
        for col, variant in enumerate(("V1", "V3")):
            axis = axes[row, col]
            if row == 0:
                axis.set_title(variant, fontsize=FONT["variant"], weight="bold", pad=5)
            for branch, pathway in pathways.items():
                band = ref.loc[
                    [(variant, stage, branch, level) for level in strengths], ["q25", "median", "q75"]
                ].to_numpy().T
                color = PATHWAY_COLORS[pathway]
                axis.fill_between(strengths, band[0], band[2], lw=0, color=color, alpha=.16)
                axis.plot(strengths, band[1], color=color, lw=1.1, ls="-", marker="o", ms=3.2)
            axis.set(**FIG7_X_AXIS)
            _black_frame(axis)
            axis.grid(axis="y", linewidth=.35, color=".89")
            axis.set_axisbelow(True)
    if ref["q25"].min() >= 0 and ref["q75"].max() <= 80:
        axes[0, 0].set(ylim=(0, 80), yticks=range(0, 81, 20))
    for axis, effect in zip(axes[:, 0], ("Single-target effect", "Additional effect of a second target")):
        axis.set_ylabel(effect, fontsize=FONT["heading"])
        axis.yaxis.set_label_coords(FIG7_Y_LABEL_X, .5)
    left = axes[0, 0].get_position()
    bottom = axes[1, 0].get_position().y0
    figure.text(left.x0 + FIG7_Y_LABEL_X * left.width - 12 / (72 * figure.get_figwidth()),
                (left.y1 + bottom) / 2, "Weighted signal reduction (% of untreated signal)",
                ha="right", va="center", rotation=90, fontsize=FONT["label"])
    for axis in axes[1]:
        axis.set_xlabel("Inhibition of each target (%)")
    add_panel_label(figure, "B")
    _save(figure, figures_dir / "Figure7B_target_effects", formats, 350)


def _plot_variant_signal_ratios(
    data: pd.DataFrame, figures_dir: Path, formats: Sequence[str], model_name: str,
) -> None:
    masks = (1, 2, ALL_SETTINGS[model_name][0])
    ratios = data.pivot(index="fit_id", columns="mask", values="effective_weight_ratio")
    if set(ratios.columns) != {0, *masks}:
        raise ValueError(f"Unexpected variant-substitution masks for {model_name}.")
    if not np.isfinite(ratios).all().all() or not ratios.gt(0).all().all():
        raise ValueError("Untreated variant-substitution ratios must be finite and positive.")
    limits = (ratios.min().min() * .84, ratios.max().max() * 1.20)
    figure, axes = plt.subplots(1, 3, figsize=figure_size(FULL_WIDTH, 57), sharey=True)
    figure.subplots_adjust(left=.114, right=.984, top=.85, bottom=.14, wspace=.16)
    all_settings = "All four settings" if model_name == "hill" else "All three settings"
    names = ("ALK–PI3K (k20)", "ALK–Shc (k23)", all_settings)
    colors = (TARGET_COLORS["pAKT"], TARGET_COLORS["pERK"], "#252525")
    for axis, mask, title, color in zip(axes, masks, names, colors):
        first, second = ratios[0], ratios[mask]
        for start, end in zip(first, second):
            axis.plot([0, 1], [start, end], lw=.48, color="#99a1a5", alpha=.65, zorder=1)
        axis.scatter(np.zeros(len(first)), first, s=6, color="#666", lw=0, alpha=.68)
        axis.scatter(np.ones(len(second)), second, s=7, color=color, lw=0, alpha=.75)
        axis.set_xlim(-.23, 1.23)
        _black_frame(axis)
        axis.set_yscale("log")
        axis.set_ylim(*limits)
        tick_values = [.03, .05, .1, .2, .3, .5, 1, 2, 3]
        if model_name == "mass_action":
            tick_values = [.02, *tick_values, 5]
        ticks = [value for value in tick_values if limits[0] < value < limits[1]]
        if not ticks:
            ticks = np.geomspace(*limits, num=3)
        axis.set_yticks(ticks, [f"{value:.3g}" for value in ticks])
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xticks([0, 1], ["Original V3", "After substitution"])
        axis.set_title(title)
    axes[0].set_ylabel("Weighted pAKT-to-pERK ratio")
    add_panel_label(figure, "B")
    _save(figure, figures_dir / "Figure4B_variant_signal_ratios", formats, 350)


def plot_pathway_figures(
    tables: dict[str, pd.DataFrame], figures_dir: Path, *, model_name: str, formats: Sequence[str],
) -> None:
    """Draw the three pathway panels from the prediction tables."""
    fit_ids = set(tables["parameters"]["fit_id"])
    preference = tables["pair_preference"]
    for variant in ("V1", "V3"):
        if set(preference.loc[preference["variant"] == variant, "fit_id"]) != fit_ids:
            raise ValueError(f"Pathway preference curves do not match the fitted parameters for {variant}.")
    if set(tables["variant_signal_ratios"]["fit_id"]) != fit_ids:
        raise ValueError("Variant signal ratios do not match the fitted parameters.")
    summary = tables["target_effects_summary"]
    if not summary["n"].eq(len(fit_ids)).all() or not np.isfinite(summary[["q25", "median", "q75"]]).all().all():
        raise ValueError("Target-effect summaries must include all fits and have finite quartiles.")
    _plot_pair_preference(preference, figures_dir, formats, model_name)
    _plot_target_effects(summary, figures_dir, formats)
    _plot_variant_signal_ratios(tables["variant_signal_ratios"], figures_dir, formats, model_name)

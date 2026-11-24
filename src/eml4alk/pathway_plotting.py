"""Render each model's pathway comparisons from its saved numerical tables."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from .pathway_analysis import ALL_SETTINGS_MASK, REFERENCE_FIT_COUNTS, SUBSTITUTIONS
from .plotting import _save_numbered_figure
from .publication_style import FONT, FULL_WIDTH, PATHWAY_COLORS, RC, TARGET_COLORS, figure_size


def _check_values(values: pd.DataFrame, shape: tuple[int, int], name: str) -> None:
    if values.shape != shape or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} must contain complete, finite values with shape {shape}.")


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
    figure.subplots_adjust(left=.14, right=.98, top=.91, bottom=.13, wspace=.12, hspace=.20)
    # Seed 7 was accepted for Hill. Use adjacent accepted seed 6 for mass action.
    first_example = "fit_seed007" if model_name == "hill" else "fit_seed006"
    examples = {first_example: "#2674ac", "fit_seed016": "#cf6a25", "fit_seed014": "#875c9b"}
    for column, variant in enumerate(("V1", "V3")):
        values = data[data.variant == variant].pivot(
            index="inhibition_strength", columns="fit_id", values="score_min"
        ).sort_index()
        _check_values(values, (19, REFERENCE_FIT_COUNTS[model_name]), f"Preference curves for {variant}")
        if not np.array_equal(np.rint(100 * values.index), np.arange(5, 100, 5)):
            raise ValueError("Preference curves require inhibition levels of 5–95% in 5% steps.")
        if not set(examples).issubset(values.columns):
            raise ValueError("Preference curves are missing the three illustrative fits.")
        percent = 100 * values.index
        upper, lower = panels[:, column]
        upper.plot(percent, values.drop(columns=list(examples)), color="#77838b", alpha=.78, lw=.55)
        for fit_id, color in examples.items():
            upper.plot(percent, values[fit_id], color=color, lw=1.3, zorder=3)
        upper.axhline(0, color="black", linestyle="--", lw=.65)
        upper.set_title(variant, weight="bold")
        if model_name == "hill":
            upper.set_ylim(-320, 250)
        lower.plot(percent, 100 * values.gt(0).mean(axis=1), ".-", color="#303a44", lw=.9, ms=3)
        lower.set(ylim=(-4, 104), yticks=[0, 50, 100], xticks=[5, 25, 50, 75, 95], xlim=(3, 97))
        lower.set_xlabel("Inhibition of each target (%)")
        for axis in (upper, lower):
            _black_frame(axis)
    panels[0, 0].set_ylabel("Difference in predicted viability (pp)\nbest EA − best EE")
    panels[1, 0].set_ylabel("Fits favoring EE (%)")
    _save_numbered_figure(figure, figures_dir, "pair_preference", formats, 350, number="Figure7A")


def _plot_target_effects(
    data: pd.DataFrame, summary: pd.DataFrame, figures_dir: Path, formats: Sequence[str], model_name: str,
) -> None:
    if data.duplicated(["fit_id", "variant", "inhibition_strength"]).any():
        raise ValueError("Target-effect tables contain duplicate fit/variant/strength rows.")
    ref = summary.set_index(["variant", "stage", "branch", "strength_percent"])
    if not ref.index.is_unique:
        raise ValueError("Target-effect summary contains duplicate conditions.")
    lower, upper = 0, 80
    if model_name == "mass_action":
        lower = min(lower, 20 * np.floor(ref["q25"].min() / 20))
        upper = max(upper, 20 * np.ceil(ref["q75"].max() / 20))
    pathways = {"erk": "MAPK/ERK", "akt": "PI3K/AKT"}
    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=figure_size(FULL_WIDTH, 102))
    figure.subplots_adjust(left=.137, right=.981, top=.915, bottom=.132, wspace=.12, hspace=.21)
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
                values = data[data.variant == variant].pivot(
                    index="fit_id", columns="inhibition_strength", values=f"{stage}_{branch}_loss"
                ).sort_index(axis=1) * 100
                _check_values(values, (REFERENCE_FIT_COUNTS[model_name], 3), f"{variant} {stage} {branch} effects")
                strength = np.rint(values.columns.to_numpy() * 100).astype(int)
                if not np.array_equal(strength, [10, 50, 80]):
                    raise ValueError("Target-effect figures require inhibition levels of 10%, 50% and 80%.")
                band = values.quantile([.25, .5, .75]).to_numpy()
                stored = ref.loc[
                    [(variant, stage, branch, int(level)) for level in strength], ["q25", "median", "q75"]
                ]
                if not np.allclose(band, stored.to_numpy().T, rtol=0, atol=1e-11):
                    raise ValueError("Target-effect summary does not match the individual-fit values.")
                color = PATHWAY_COLORS[pathway]
                axis.fill_between(strength, band[0], band[2], lw=0, color=color, alpha=.16)
                axis.plot(strength, band[1], color=color, lw=1.1, ls="-", marker="o", ms=3.2)
            axis.set(xlim=(5, 85), ylim=(lower, upper), xticks=[10, 50, 80], yticks=np.arange(lower, upper + 1, 20))
            _black_frame(axis)
            axis.grid(axis="y", linewidth=.35, color=".89")
            axis.set_axisbelow(True)
        panel = axes[row, 0].get_position()
        figure.text(
            .078, (panel.y0 + panel.y1) / 2,
            ["Single-target effect", "Additional effect of a second target"][row],
            ha="center", va="center", rotation=90, fontsize=FONT["heading"],
        )
    figure.text(
        .034, .47, "Weighted signal reduction (% of untreated signal)",
        ha="center", va="center", rotation=90, fontsize=FONT["label"],
    )
    for axis in axes[1]:
        axis.set_xlabel("Inhibition of each target (%)")
    _save_numbered_figure(figure, figures_dir, "target_effects", formats, 360, number="Figure7B")


def _plot_variant_signal_ratios(
    data: pd.DataFrame, figures_dir: Path, formats: Sequence[str], model_name: str,
) -> None:
    masks = (1, 2, ALL_SETTINGS_MASK[model_name])
    ratios = data.pivot(index="fit_id", columns="mask", values="effective_weight_ratio")
    if set(ratios.columns) != {0, *masks}:
        raise ValueError(f"Unexpected variant-substitution masks for {model_name}.")
    if "switches" in data:
        switches = {mask: "+".join(name for i, name in enumerate(SUBSTITUTIONS) if mask & (1 << i)) or "none"
                    for mask in (0, *masks)}
        if not data["mask"].map(switches).equals(data["switches"]):
            raise ValueError(f"Substitution names disagree with masks for {model_name}.")
    _check_values(ratios, (REFERENCE_FIT_COUNTS[model_name], 4), "Untreated variant-substitution ratios")
    if not ratios.gt(0).all().all():
        raise ValueError("Untreated variant-substitution ratios must be positive for the logarithmic axis.")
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
        axis.yaxis.set_major_locator(FixedLocator(ticks))
        axis.yaxis.set_major_formatter(ScalarFormatter())
        axis.set_yticklabels([f"{value:g}" for value in ticks])
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xticks([0, 1], ["Original V3", "After substitution"])
        axis.set_title(title)
    axes[0].set_ylabel("Weighted pAKT-to-pERK ratio")
    _save_numbered_figure(figure, figures_dir, "variant_signal_ratios", formats, 350, number="Figure4B")


def plot_pathway_figures(
    tables_dir: Path, figures_dir: Path, *, model_name: str = "hill", formats: Sequence[str] = ("png", "pdf", "svg"),
) -> None:
    """Draw pathway comparisons for the specified model's reference fits."""
    if model_name not in REFERENCE_FIT_COUNTS:
        raise ValueError(f"Unsupported model for pathway figures: {model_name!r}.")
    names = ("pair_preference", "target_effects", "target_effects_summary", "variant_signal_ratios")
    paths = {name: tables_dir / f"{name}.csv" for name in names}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing pathway-comparison tables: " + ", ".join(missing))
    tables = {name: pd.read_csv(path) for name, path in paths.items()}
    required_columns = {
        "pair_preference": {"fit_id", "variant", "inhibition_strength", "score_min"},
        "target_effects": {"fit_id", "variant", "inhibition_strength", "single_erk_loss", "single_akt_loss",
                  "additional_erk_loss", "additional_akt_loss"},
        "target_effects_summary": {"variant", "stage", "branch", "strength_percent", "q25", "median", "q75"},
        "variant_signal_ratios": {"fit_id", "mask", "effective_weight_ratio"},
    }
    for name, required in required_columns.items():
        missing_columns = required - set(tables[name].columns)
        if missing_columns:
            raise ValueError(f"{paths[name].name} is missing columns: {sorted(missing_columns)}")
    fit_ids = set(tables["pair_preference"]["fit_id"])
    if (len(fit_ids) != REFERENCE_FIT_COUNTS[model_name]
            or any(set(tables[name]["fit_id"]) != fit_ids for name in ("target_effects", "variant_signal_ratios"))):
        raise ValueError(f"Pathway tables must contain the same {REFERENCE_FIT_COUNTS[model_name]} {model_name} fits.")
    plt.rcParams.update(RC)
    _plot_pair_preference(tables["pair_preference"], figures_dir, formats, model_name)
    _plot_target_effects(tables["target_effects"], tables["target_effects_summary"], figures_dir, formats, model_name)
    _plot_variant_signal_ratios(tables["variant_signal_ratios"], figures_dir, formats, model_name)

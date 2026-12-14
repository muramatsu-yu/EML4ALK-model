"""Deterministic, non-interactive plots generated from exported CSV tables."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
from matplotlib import font_manager
import numpy as np
import pandas as pd

from .publication_style import (
    FONT, MM, FULL_WIDTH, HALF_WIDTH, PATHWAY_COLORS, RC, figure_size,
    add_colorbar_end_labels, add_panel_label, add_pathway_legend, color_target_labels,
)

from .simulation import PROTEIN_INTEGRAL_POOLS, TimeCourses


# Apply the shared publication typography and export settings.
matplotlib.rcParams.update(RC)

MODEL_MEAN_STYLE = {"color": "#171717", "linewidth": 1.35, "zorder": 2}


def _save(fig: plt.Figure, output_stem: Path, formats: Sequence[str], dpi: int) -> list[Path]:
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError as exc:
        raise ValueError("Arial is required for these figures. Install Arial before plotting.") from exc
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suffix in formats:
        path = output_stem.with_suffix(f".{suffix}")
        kwargs = {"bbox_inches": None}
        if suffix.lower() in {"png", "svg"}:
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


# Display names only: CSV identifiers and condition selection stay unchanged.
DRUG_LABELS = {
    "AKTVIII": ("AKTi", "AKT VIII"),
    "ERL": ("ErbB1i", "erlotinib"),
    "LOR": ("ALKi", "lorlatinib"),
    "MEKi": ("MEKi", "U0126"),
    "SAP": ("ErbB2/3i", "sapitinib"),
    "HRG": ("HRG", None),
}


def drug_display_name(name: str, *, full: bool = False, multiline: bool = False) -> str:
    """Use the same inhibitor names in headings and parameter tick labels."""
    short, compound = DRUG_LABELS.get(name, (name, None))
    if not full or compound is None:
        return short
    separator = "\n" if multiline else " "
    return f"{short}{separator}({compound})"


def condition_label(row: pd.Series | dict[str, object]) -> str:
    """A short display label; fixed-LOR and HRG selection use the original keys."""
    labels = [drug_display_name(str(row["drug"]))]
    if bool(row["with_fixed_lor"]):
        labels.append(drug_display_name("LOR"))
    if bool(row["with_hrg"]):
        labels.append(drug_display_name("HRG"))
    return " + ".join(labels)


def plot_dose_responses(
    processed: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Plot all dose-response conditions in a separate figure per variant.

    Each condition shows measurements, targets, individual predictions
    and their arithmetic mean.
    """
    keys = ["drug", "with_hrg", "with_fixed_lor", "variant"]
    required_processed = set(keys + ["concentration", "target_viability", "raw_mean", "raw_std"])
    required_predictions = set(keys + ["concentration", "fit_id", "predicted_viability"])
    missing_processed = required_processed - set(processed.columns)
    missing_predictions = required_predictions - set(predictions.columns)
    if missing_processed or missing_predictions:
        raise ValueError(
            f"Dose-response tables are missing columns: "
            f"processed={sorted(missing_processed)}, predictions={sorted(missing_predictions)}"
        )

    letters = {"V1": "A", "V3": "B"}
    if unknown := set(processed["variant"]) - letters.keys():
        raise ValueError(f"Unknown dose-response variants: {unknown}")
    panel_width, panel_height = 37.125, 22.5
    column_gap, row_gap = 4.5, 7.0
    left, right, top, bottom = 15.0, 3.0, 12.0, 13.0
    paths = []
    for variant, variant_data in processed.groupby("variant", sort=True):
        conditions = list(
            variant_data[keys[:-1]].drop_duplicates().itertuples(index=False, name=None)
        )
        ncols = min(4, len(conditions))
        nrows = math.ceil(len(conditions) / ncols)
        width = left + ncols * panel_width + (ncols - 1) * column_gap + right
        height = top + nrows * panel_height + (nrows - 1) * row_gap + bottom
        fig, axes = plt.subplots(nrows, ncols, figsize=figure_size(width, height),
                                 squeeze=False, sharex=True, sharey=True)
        fig.subplots_adjust(left=left / width, right=1 - right / width,
                            bottom=bottom / height, top=1 - top / height,
                            wspace=column_gap / panel_width, hspace=row_gap / panel_height)
        for index, (drug, with_hrg, with_fixed_lor) in enumerate(conditions):
            row, col = divmod(index, ncols)
            ax = axes[row, col]
            mask = (
                (variant_data["drug"] == drug)
                & (variant_data["with_hrg"] == with_hrg)
                & (variant_data["with_fixed_lor"] == with_fixed_lor)
            )
            observed = variant_data.loc[mask].sort_values("concentration")
            prediction_mask = (
                (predictions["variant"] == variant)
                & (predictions["drug"] == drug)
                & (predictions["with_hrg"] == with_hrg)
                & (predictions["with_fixed_lor"] == with_fixed_lor)
            )
            predicted = predictions.loc[prediction_mask]
            _dose_response_panel(ax, observed, predicted)
            ax.set_xlabel("Concentration (µM)" if row == nrows - 1 else "")
            ax.set_ylabel("Viability (%)" if col == 0 else "")
            ax.tick_params(labelbottom=row == nrows - 1, labelleft=col == 0)

        for ax in axes.flat[len(conditions):]:
            ax.set_visible(False)
        fig.text(.5, 1 - 5.0 / height, f"EML4::ALK {variant}",
                 ha="center", va="center", fontsize=FONT["title"], fontweight="bold")
        _panel_legend(axes[0, 0], loc="lower left")
        letter = letters[variant]
        add_panel_label(fig, letter)
        paths.extend(_save(fig, output_dir / f"FigureS1{letter}_dose_response_{variant}", formats, dpi))
    return paths


def _panel_legend(ax: plt.Axes, *, loc: str = "upper left") -> None:
    """A vertical series key in the first panel only, using publication fonts."""
    ax.legend(loc=loc, ncol=1, frameon=False, fontsize=FONT["legend"],
              handlelength=1.5, handletextpad=.5, labelspacing=.25, borderaxespad=.5)

def _dose_response_panel(ax: plt.Axes, observed: pd.DataFrame, predicted: pd.DataFrame) -> None:
    """Draw individual fits, their mean, measurements and fitted targets."""
    positive = observed["concentration"] > 0
    if not predicted.empty:
        predicted = predicted.loc[predicted["concentration"] > 0]
        for _, curve in predicted.groupby("fit_id", sort=True):
            curve = curve.sort_values("concentration")
            ax.plot(curve["concentration"], curve["predicted_viability"],
                    color="tab:blue", linewidth=.4, alpha=0.2, zorder=0)
        mean = predicted.groupby("concentration", sort=True)["predicted_viability"].mean()
        ax.plot(mean.index, mean.to_numpy(), **MODEL_MEAN_STYLE,
                label=f"Model mean (n={predicted['fit_id'].nunique()})")
    ax.errorbar(
        observed.loc[positive, "concentration"],
        observed.loc[positive, "raw_mean"],
        yerr=observed.loc[positive, "raw_std"].fillna(0),
        fmt="o",
        color="0.55",
        markersize=2.2,
        capsize=1.2,
        elinewidth=.55,
        label="Measurements",
        zorder=3,
    )
    ax.scatter(
        observed.loc[positive, "concentration"],
        observed.loc[positive, "target_viability"],
        marker="x",
        color="black",
        s=7, linewidths=.7,
        path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white")],
        label="Preprocessed target",
        zorder=4,
    )
    ax.set_xscale("log")
    # Display 0–130% viability without clipping the source measurements.
    ax.set_ylim(0, 130)
    ax.set_yticks(np.arange(0, 121, 20))
    ax.grid(True, alpha=0.3)
    ax.set_title(condition_label(observed.iloc[0]))
    ax.set_xlabel("Concentration (µM)")
    ax.set_ylabel("Viability (%)")


# Conditions are (drug, with_hrg, with_fixed_lor), in manuscript column order.
MANUSCRIPT_SINGLE_CONDITIONS = tuple((drug, False, False) for drug in ("ERL", "SAP", "LOR", "MEKi"))
MANUSCRIPT_AKT_CONDITIONS = (
    ("AKTVIII", False, False),
    ("AKTVIII", False, True),
    ("AKTVIII", True, False),
    ("AKTVIII", True, True),
)
MANUSCRIPT_SINGLE_HEADINGS = tuple(
    drug_display_name(drug, full=True, multiline=True)
    for drug, _, _ in MANUSCRIPT_SINGLE_CONDITIONS
)
MANUSCRIPT_AKT_HEADINGS = tuple(
    drug_display_name(drug, full=not with_lor)
    + (f" + {drug_display_name('LOR')}" if with_lor else "")
    for drug, _, with_lor in MANUSCRIPT_AKT_CONDITIONS
)


def _manuscript_dose_figure(
    processed: pd.DataFrame,
    predictions: pd.DataFrame,
    block: str,
) -> plt.Figure:
    """One manuscript panel: shared scales, labels per row and per column.

    The display range is 0–130%. Source measurements, errors, targets
    and fitted predictions retain their original values outside that window.
    """
    from matplotlib.lines import Line2D

    sections = {
        "A": (MANUSCRIPT_SINGLE_CONDITIONS, MANUSCRIPT_SINGLE_HEADINGS),
        "B": (MANUSCRIPT_AKT_CONDITIONS, MANUSCRIPT_AKT_HEADINGS),
    }
    conditions, headings = sections[block]
    # Validate all requested panels before creating a figure.
    selected = []
    for variant in ("V1", "V3"):
        for drug, with_hrg, with_fixed_lor in conditions:
            selection = dict(variant=variant, drug=drug, with_hrg=with_hrg,
                             with_fixed_lor=with_fixed_lor)
            frames = []
            for frame in (processed, predictions):
                mask = pd.Series(True, index=frame.index)
                for key, value in selection.items():
                    mask &= frame[key] == value
                part = frame.loc[mask].sort_values("concentration")
                if part.empty or not part["concentration"].gt(0).any():
                    raise ValueError(f"Missing manuscript dose-response condition: {selection}")
                frames.append(part)
            selected.append(frames)

    width, height = FULL_WIDTH, 89.0
    fig, axes = plt.subplots(2, 4, figsize=figure_size(width, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=15 / width, right=1 - 3 / width, bottom=9 / height,
                        top=1 - 15 / height, wspace=9 / 33.75, hspace=11 / 27)
    for index, ax in enumerate(axes.flat):
        row, col = divmod(index, 4)
        observed, predicted = selected[index]
        _dose_response_panel(ax, observed, predicted)
        ax.set_title("")
        ax.set_xlabel("Concentration (µM)" if row == 1 else "")
        ax.set_ylabel("Viability (%)" if col == 0 else "")
        # Shared axes retain tick values in every panel.
        ax.tick_params(labelbottom=True, labelleft=True)

    top = axes[0, 0].get_position().y1
    for col, heading in enumerate(headings):
        box = axes[0, col].get_position()
        fig.text((box.x0 + box.x1) / 2, top + 2.0 / height, heading,
                 ha="center", va="bottom", fontsize=FONT["heading"], fontweight="bold")
    if block == "B":
        for first, last, label in ((0, 1, f"w/o {drug_display_name('HRG', full=True)}"),
                                   (2, 3, f"with {drug_display_name('HRG', full=True)}")):
            left = axes[0, first].get_position().x0
            right = axes[0, last].get_position().x1
            line_y = top + 6.4 / height
            fig.add_artist(Line2D([left, right], [line_y, line_y],
                                 transform=fig.transFigure, linewidth=.6, color=".2"))
            fig.text((left + right) / 2, top + 7.8 / height, label,
                     ha="center", va="bottom", fontsize=FONT["heading"], fontweight="bold")
    _panel_legend(axes[0, 0], loc="lower left")

    _variant_row_labels(fig, axes, ("V1", "V3"))
    add_panel_label(fig, block)
    return fig



def _variant_row_labels(fig: plt.Figure, axes: np.ndarray, variants: Sequence[str]) -> None:
    """Place rotated variant headings outside each row's y-axis label."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.get_figwidth() / MM
    for row, variant in enumerate(variants):
        ax = axes[row, 0]
        label_box = ax.yaxis.label.get_window_extent(renderer).transformed(
            fig.transFigure.inverted())
        box = ax.get_position()
        fig.text(label_box.x0 - 1.2 / width, (box.y0 + box.y1) / 2, variant,
                 ha="right", va="center", rotation=90, fontsize=FONT["variant"], fontweight="bold")


def plot_manuscript_dose_responses(
    processed: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figure 2B: AKTVIII conditions with shared axes and drug/HRG headings."""
    fig = _manuscript_dose_figure(processed, predictions, "B")
    return _save(fig, output_dir / "Figure2B_dose_response_AKTVIII", formats, dpi)


def plot_manuscript_single_agents(
    processed: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figure 2A: ERL/SAP/LOR/MEKi with shared axes and drug headings."""
    fig = _manuscript_dose_figure(processed, predictions, "A")
    return _save(fig, output_dir / "Figure2A_dose_response_single_agents", formats, dpi)


def plot_time_courses(
    time_courses: TimeCourses,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figure S3: baseline pALK, pERK, and pAKT courses and their mean."""

    if not time_courses.fit_ids:
        raise ValueError("Figure S3 requires baseline time courses.")
    variants, species = time_courses.variants, time_courses.species
    time_minutes = time_courses.time_seconds / 60.0
    fit_order = np.argsort(time_courses.fit_ids)
    width, height = FULL_WIDTH, 91.0
    fig, axes = plt.subplots(len(variants), len(species),
                             figsize=figure_size(width, height), squeeze=False,
                             sharex=True, sharey="col")
    fig.subplots_adjust(left=17 / width, right=1 - 3 / width,
                        bottom=10 / height, top=1 - 14 / height,
                        wspace=.28, hspace=.25)
    for row, variant in enumerate(variants):
        for col, species_name in enumerate(species):
            ax = axes[row, col]
            values = time_courses.values[:, row, col, :]
            for fit_index in fit_order:
                ax.plot(time_minutes, values[fit_index],
                        color="tab:blue", linewidth=.4, alpha=0.4, zorder=0)
            ax.plot(time_minutes, values.mean(axis=0), **MODEL_MEAN_STYLE, label="Model mean")
            ax.set_title(species_name if row == 0 else "", fontweight="bold")
            ax.set_xlabel("Time (min)" if row == len(variants) - 1 else "")
            ax.set_ylabel("Concentration" if col == 0 else "")
            ax.tick_params(labelleft=True)
            ax.grid(True, alpha=0.3)
    fig.suptitle("Signal time courses", y=1 - 2 / height)
    _variant_row_labels(fig, axes, variants)
    return _save(fig, output_dir / "FigureS3_time_courses", formats, dpi)


def _readable_parameter_log_ticks(ax: plt.Axes) -> None:
    """Label 1/2/5 multiples when the plotted range spans only a few decades."""

    low, high = ax.get_xlim()
    decades = math.log10(high / low)
    subdivisions = (1.0, 2.0, 5.0) if decades <= 2.5 else (1.0,)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subdivisions, numticks=15))
    ax.xaxis.set_major_formatter(
        LogFormatterSciNotation(base=10, labelOnlyBase=False,
                                minor_thresholds=(np.inf, np.inf))
    )
    # Major ticks already include 2 and 5 for narrow ranges; keep the remaining
    # minor ticks unlabelled so the labelled values never appear twice.
    minor_subdivisions = ((3, 4, 6, 7, 8, 9) if len(subdivisions) > 1
                          else tuple(range(2, 10)))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=minor_subdivisions, numticks=100))
    ax.tick_params(axis="x", which="minor", labelbottom=False)


def _parameter_boxplot(
    ax: plt.Axes,
    names: Sequence[str],
    values: Sequence[np.ndarray],
    *,
    log_scale: bool,
    readable_log_ticks: bool = False,
) -> None:
    positions = np.arange(1, len(names) + 1)
    ax.boxplot(values, orientation="horizontal", positions=positions,
               widths=0.6, showfliers=False, zorder=4)
    rng = np.random.default_rng(42)
    for position, points in zip(positions, values):
        ax.scatter(points, position + rng.uniform(-0.18, 0.18, len(points)),
                   s=6, color="black", alpha=0.65, zorder=3)
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    if log_scale:
        ax.set_xscale("log")
        if readable_log_ticks:
            _readable_parameter_log_ticks(ax)
    ax.set_xlabel("Parameter value (log scale)" if log_scale else "Parameter value")
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle="--", alpha=0.3)


def _viability_parameter_figure(parameter_table: pd.DataFrame, title: str) -> plt.Figure:
    """Omit intercepts; use log coefficients for all -1, otherwise symlog of
    each fit's coefficients multiplied by its intercept. Source values are unchanged.
    """
    parameters = parameter_table.pivot(index="fit_id", columns="parameter_name", values="value")
    parameters = parameters.reindex(index=parameter_table["fit_id"].drop_duplicates(),
                                    columns=parameter_table["parameter_name"].drop_duplicates())
    if "intercept" not in parameters or not parameters["intercept"].isin((-1, 1)).all():
        raise ValueError("Viability intercepts must be -1 or +1 in every fit for this plot.")
    coefficients = parameters.drop(columns="intercept")
    values = coefficients.to_numpy(dtype=float).T
    if not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Viability coefficients must be finite and positive for this plot.")
    log_scale = parameters["intercept"].eq(-1).all()
    if not log_scale:
        values = coefficients.mul(parameters["intercept"], axis="index").to_numpy(dtype=float).T
    height = max(60, 3.2 * len(parameters.columns) + 22)
    fig, ax = plt.subplots(figsize=figure_size(HALF_WIDTH, height))
    _parameter_boxplot(ax, coefficients.columns, list(values),
                       log_scale=log_scale, readable_log_ticks=log_scale)
    if not log_scale:
        # Keep the linear region no larger than the smallest plotted magnitude.
        ax.set_xscale("symlog", linthresh=float(np.min(np.abs(values))))
        ax.set_xlabel("Coefficient × intercept (symlog scale)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_parameter_distributions(
    parameter_table: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Plot fitted values without changing the source table.

    Viability plots omit intercepts and require finite, positive coefficients.
    All -1 intercepts use log coefficients; otherwise, valid -1/+1 intercepts
    multiply each fit's coefficients for a symlog fallback.
    """

    required = {"fit_id", "parameter_type", "parameter_name", "value"}
    missing = required - set(parameter_table.columns)
    if missing:
        raise ValueError(f"Parameter table is missing columns: {sorted(missing)}")
    paths: list[Path] = []
    for parameter_type in parameter_table["parameter_type"].drop_duplicates():
        subset = parameter_table.loc[parameter_table["parameter_type"] == parameter_type]
        title = str(parameter_type).replace("_", " ").title()
        if parameter_type == "viability_parameter":
            fig = _viability_parameter_figure(subset, title)
        else:
            names = list(subset["parameter_name"].drop_duplicates())
            if parameter_type == "inhibition_constant":
                # Receptors first, then downstream targets; keep other names in input order.
                order = ("LOR", "ERL", "SAP", "AKTVIII", "MEKi")
                names = [name for name in order if name in names] + [name for name in names if name not in order]
            values = [subset.loc[subset["parameter_name"] == name, "value"].to_numpy(float) for name in names]
            values = [value[np.isfinite(value)] for value in values]
            fig, ax = plt.subplots(figsize=figure_size(HALF_WIDTH, max(60, 3.2 * len(names) + 22)))
            positive = all(np.all(value > 0) for value in values)
            display_names = ([drug_display_name(name) for name in names]
                             if parameter_type == "inhibition_constant" else names)
            _parameter_boxplot(ax, display_names, values, log_scale=positive,
                               readable_log_ticks=parameter_type == "inhibition_constant")
            ax.set_title(title)
            fig.tight_layout()
        prefix = {
            "model_parameter": "FigureS2A_",
            "initial_concentration": "FigureS2B_",
            "inhibition_constant": "FigureS2C_",
            "viability_parameter": "FigureS2D_",
        }.get(parameter_type, "")
        if prefix:
            add_panel_label(fig, prefix[-2])
        paths.extend(_save(fig, output_dir / f"{prefix}parameter_distribution_{parameter_type}", formats, dpi))
    return paths


def _rank_matrix(summary: pd.DataFrame, targets: Sequence[str], value_column: str) -> np.ndarray:
    matrix = np.full((len(targets), len(targets)), np.nan)
    index = {target: i for i, target in enumerate(targets)}
    for row in summary.itertuples(index=False):
        i = index[getattr(row, "target_a")]
        j = index[getattr(row, "target_b")]
        value = float(getattr(row, value_column))
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix


def plot_rank_summaries(
    summaries: dict[float, pd.DataFrame], output_dir: Path, *,
    ranked_predictions: dict[float, pd.DataFrame], top_n: int = 10,
    formats: Sequence[str] = ("png", "pdf", "svg"), dpi: int = 300,
) -> list[Path]:
    """Select baseline top pairs separately by strength and variant for Fig 5C."""
    strengths = sorted(summaries)
    if not strengths or summaries.keys() != ranked_predictions.keys():
        raise ValueError("The top-pair comparison requires matching rank tables for each inhibition level.")
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    width, height = max(FULL_WIDTH, 15 + 15.5 * top_n), 120.
    fig, axes = plt.subplots(2, len(strengths), figsize=figure_size(width, height),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=17/width, right=1-2/width, bottom=29/height, top=1-13/height,
                        hspace=.87, wspace=.15)
    # Align the inhibition label with the percentage headings as in Fig. 5A/B.
    first = axes[0, 0].get_position()
    heading_y = first.y1 + 3.5 / height
    fig.text(first.x0 + 3.5 / width, heading_y, "Per-target\ninhibition",
             ha="right", va="center", fontsize=FONT["label"])
    visible_targets = []
    pair_counts = []
    for col, strength in enumerate(strengths):
        summary = summaries[strength]
        ranked = ranked_predictions[strength]
        for row, variant in enumerate(("V1", "V3")):
            ax = axes[row, col]
            subset = summary.loc[(summary["scenario"] == "baseline") & (summary["variant"] == variant)]
            raw = ranked.loc[(ranked["scenario"] == "baseline") & (ranked["variant"] == variant)]
            if subset.empty or raw.empty:
                raise ValueError(f"No baseline ranks for {variant} at {strength:g}.")
            top = subset.nsmallest(top_n, "mean_rank")
            labels = top["target_a"].astype(str) + " + " + top["target_b"].astype(str)
            values = [raw.loc[(raw["target_a"] == pair.target_a) & (raw["target_b"] == pair.target_b),
                              "rank"].to_numpy(dtype=float) for pair in top.itertuples(index=False)]
            n_fits = raw["fit_id"].nunique()
            if any(len(points) != n_fits or not np.isfinite(points).all() for points in values):
                raise ValueError(f"Incomplete ranks for top pairs: {variant}, {strength:g}.")
            positions = np.arange(len(top))
            ax.boxplot(values, positions=positions, widths=.55, showfliers=False)
            rng = np.random.default_rng(42)
            for position, points in zip(positions, values):
                ax.scatter(position + rng.uniform(-.18, .18, len(points)), points,
                           s=5, color="tab:blue", alpha=.45)
            ax.set_xticks(positions, labels, rotation=58, ha="right")
            color_target_labels(ax)
            ax.grid(axis="y", alpha=.3)
            if row == 0:
                box = ax.get_position()
                fig.text((box.x0 + box.x1) / 2, heading_y, f"{100 * strength:g}%",
                         ha="center", va="center", fontsize=FONT["heading"], fontweight="bold")
            visible_targets.extend(labels)
            pair_counts.append(len(subset))
    axes[0, 0].set_ylim(.5, max(pair_counts) + .5)
    for row, variant in enumerate(("V1", "V3")):
        ax = axes[row, 0]
        box = ax.get_position()
        fig.text(3 / width, (box.y0 + box.y1)/2, variant, rotation=90, ha="center", va="center",
                 fontweight="bold", fontsize=FONT["variant"])
        ax.set_ylabel("Viability rank\n(1 = lowest viability)")
    add_pathway_legend(fig, y=4.5/height, targets=visible_targets)
    add_panel_label(fig, "C")
    return _save(fig, output_dir / "Figure5C_top_pairs_comparison", formats, dpi)


def plot_parameter_set_rank_heatmaps(
    ranked_predictions: pd.DataFrame,
    output_dir: Path,
    *,
    pair_inhibition: float,
    figure_prefix: str = "Figure6",
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Plot baseline ranks, one row per accepted fit, to expose uncertainty.

    Target pairs are ordered by their mean rank within each variant/scenario,
    while fit rows use average-linkage clustering with correlation distance.
    Constant rows follow in seed order because their correlation distance is
    undefined.
    """

    required = {
        "fit_id",
        "seed",
        "variant",
        "scenario",
        "target_a",
        "target_b",
        "rank",
    }
    missing = required - set(ranked_predictions.columns)
    if missing:
        raise ValueError(
            f"Ranked prediction table is missing columns: {sorted(missing)}"
        )
    ranked_predictions = ranked_predictions.loc[ranked_predictions["scenario"] == "baseline"]
    if ranked_predictions.empty:
        raise ValueError("Parameter-set rank heatmaps require baseline pair ranks.")
    paths: list[Path] = []
    for (variant, scenario), subset in ranked_predictions.groupby(
        ["variant", "scenario"], sort=True
    ):
        values = subset.copy()
        values["target_pair"] = (
            values["target_a"].astype(str) + " + " + values["target_b"].astype(str)
        )
        pair_order = (
            values.groupby("target_pair", sort=False)["rank"]
            .mean()
            .sort_values(kind="stable")
            .index.tolist()
        )
        fit_order = (
            values[["fit_id", "seed"]]
            .drop_duplicates()
            .sort_values(["seed", "fit_id"], kind="stable")["fit_id"]
            .tolist()
        )
        matrix = values.pivot(index="fit_id", columns="target_pair", values="rank")
        matrix = matrix.reindex(index=fit_order, columns=pair_order)
        if matrix.isna().any().any():
            raise ValueError(
                f"Incomplete fit/pair rank matrix for {variant}, {scenario}."
            )

        from scipy.cluster.hierarchy import leaves_list, linkage

        variable = matrix.max(axis=1) > matrix.min(axis=1)
        clusterable = matrix.loc[variable]
        if len(clusterable) > 1:
            order = leaves_list(linkage(clusterable.to_numpy(float),
                                       method="average", metric="correlation"))
            matrix = pd.concat([clusterable.iloc[order], matrix.loc[~variable]])

        width, height = FULL_WIDTH, max(113.0, 1.5 * len(fit_order) + 43)
        fig, ax = plt.subplots(figsize=figure_size(width, height))
        fig.subplots_adjust(left=7 / width, right=1 - 18 / width,
                            top=1 - 12 / height, bottom=29 / height)
        image = ax.imshow(matrix.to_numpy(float), cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(pair_order)), pair_order, rotation=90)
        color_target_labels(ax)
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("Accepted parameter set")
        ax.set_title(f"Parameter-set viability ranks — EML4::ALK {variant}\n"
                     f"Pair-target inhibition: {100 * pair_inhibition:g}%")
        cax = fig.add_axes([1 - 15 / width, 29 / height, 2 / width,
                            1 - 41 / height])
        colorbar = fig.colorbar(image, ax=ax, cax=cax, label="Viability rank (1 = lowest viability)")
        add_colorbar_end_labels(colorbar, top="High\nviability", bottom="Low\nviability", ha="left")
        add_pathway_legend(fig, y=5 * MM / fig.get_figheight(), targets=pair_order)
        letter = {"V1": "A", "V3": "B"}[variant]
        add_panel_label(fig, letter)
        prefix = f"{figure_prefix}{letter}_"
        paths.extend(
            _save(
                fig,
                output_dir / f"{prefix}parameter_set_ranks_{variant}_{scenario}",
                formats,
                dpi,
            )
        )
    return paths


_SENSITIVITY_GROUPS = {
    "model_parameter": {
        "RTK (ALK/ERBB)": (
            "kf1 kr1 kf2 kr2 kf10 kr10 kf19 kr19 kf47 kf49 K_COND_V1 K_COND_V3"
        ).split(),
        "PI3K/AKT": (
            "kf3 kf4 kf5 kf12 k20_V1 k20_V3 kf21 kf22 V30 K30 "
            "V42 K42 V43 K43 V44 K44 V45 K45"
        ).split(),
        "RAS/ERK": (
            "kf6 kf7 kf8 kf15 k23_V1 k23_V3 kf24 kf25 kf27 V29 K29 "
            "V32 K32 V34 K34 V35 K35 V36 K36 V37 K37 V38 K38 V39 K39 V40 K40"
        ).split(),
    },
    "initial_concentration": {
        "RTK (ALK/ERBB)": "GF1 ErbB1 GF2 ErbB2_3 ALK HRG V3_ErbB".split(),
        "PI3K/AKT": "PI3K PI AKT".split(),
        "RAS/ERK": "Shc GS Ras_GDP Raf MEK ERK".split(),
    },
}


def plot_sensitivity(
    sensitivity: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Group kinetic parameters by reaction pathway; rank initial levels within variant.

    RTK recruitment of PI3K or Shc belongs to its downstream branch. Shared
    receptor regulation (including K_COND, which acts on both branches) belongs
    to RTK. Each box retains the signed sensitivities of the individual fits.
    """

    required = {"fit_id", "variant", "target_type", "target_name", "sensitivity"}
    missing = required - set(sensitivity.columns)
    if missing:
        raise ValueError(f"Sensitivity table is missing columns: {sorted(missing)}")
    variants = sorted(sensitivity["variant"].astype(str).unique())
    plot_groups = (
        ("model_parameter", "model parameters", "Figure8A_sensitivity_model_parameters"),
        (
            "initial_concentration",
            "initial concentrations",
            "Figure8B_sensitivity_initial_concentrations",
        ),
    )
    paths: list[Path] = []
    for target_type, title, filename in plot_groups:
        type_data = sensitivity.loc[sensitivity["target_type"] == target_type]
        if type_data.empty:
            continue
        pathways = {name: group for group, names in _SENSITIVITY_GROUPS[target_type].items()
                    for name in names}
        observed = set(type_data["target_name"])
        if unknown := observed - pathways.keys():
            raise ValueError(f"Unclassified {target_type} sensitivity targets: {sorted(unknown)}")
        fig, axes = plt.subplots(
            len(variants),
            1,
            figsize=figure_size(FULL_WIDTH, 60 * len(variants) + 8),
            squeeze=False,
            sharey=True,
        )
        for ax, variant in zip(axes.flat, variants):
            variant_data = type_data.loc[type_data["variant"] == variant]
            if target_type == "model_parameter":
                labels = [name for name in pathways if name in observed]
                for index in range(1, len(labels)):
                    if pathways[labels[index]] != pathways[labels[index - 1]]:
                        ax.axvline(index + .5, color=".73", linewidth=.6, zorder=0)
            else:
                scores = variant_data.groupby("target_name")["sensitivity"].agg(
                    lambda values: float(np.nanmean(np.abs(values)))
                )
                labels = scores.sort_values(ascending=False, kind="stable").index.tolist()
            values = [
                variant_data.loc[
                    variant_data["target_name"] == target_name,
                    "sensitivity",
                ].dropna()
                for target_name in labels
            ]
            ax.boxplot(values, tick_labels=labels, showfliers=False)
            ax.axhline(0, color="0.35", linewidth=0.8)
            ax.tick_params(axis="x", labelrotation=90)
            for label in ax.get_xticklabels():
                label.set_color(PATHWAY_COLORS[pathways[label.get_text()]])
            ax.set_ylabel("Sensitivity")
            ax.set_title(f"EML4::ALK {variant}")
        fig.suptitle(f"Viability sensitivity to {title}")
        add_pathway_legend(fig, y=5 * MM / fig.get_figheight())
        fig.tight_layout(rect=(0, 7 * MM / fig.get_figheight(), 1, 1))
        add_panel_label(fig, "A" if target_type == "model_parameter" else "B")
        paths.extend(_save(fig, output_dir / filename, formats, dpi))
    return paths


FLUX_POINT_STYLES = {"V1": ("#444444", "o"), "V3": ("#D77716", "^")}


def _individuals_and_boxplots(ax: plt.Axes, frame: pd.DataFrame, *, category: str,
                         categories: Sequence[str], value: str,
                         variants: Sequence[str]) -> None:
    """Overlay all finite fit values and boxplots, including outliers as points."""
    offsets = np.linspace(-.23, .23, len(variants)) if len(variants) > 1 else [0.]
    rng = np.random.default_rng(42)
    for variant, offset in zip(variants, offsets):
        color, marker = FLUX_POINT_STYLES[variant]
        label = variant
        if len(variants) == 2:
            label += " (left)" if offset < 0 else " (right)"
        first = True
        for x, name in enumerate(categories):
            group = frame.loc[(frame["variant"] == variant) & (frame[category] == name)]
            values = group[value].to_numpy(float)
            valid = np.isfinite(values)
            if not valid.any():
                continue
            center = x + offset
            ax.scatter(center + rng.uniform(-.12, .12, valid.sum()),
                       values[valid], s=5, marker=marker, color=color, alpha=.48, edgecolors="none",
                       label=label if first else None, zorder=2)
            ax.boxplot([values[valid]], positions=[center], widths=.39,
                       patch_artist=False, medianprops={"color": "black", "linewidth": .85},
                       showfliers=False, manage_ticks=False, zorder=3)
            first = False
    ax.set_xticks(range(len(categories)), categories)
    ax.set_xlim(-.5, len(categories) - .5)
    ax.grid(axis="y", color=".9", linewidth=.7)
    ax.set_axisbelow(True)


def plot_protein_integrals(
    integrals: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Plot baseline protein AUCs (area under the concentration-time curve).

    Each point pairs V1 (x) and V3 (y) from the same fitted parameter set.
    Each protein panel uses its own log scale with matching x/y limits;
    the dashed line marks equal AUCs (V1 = V3).
    """
    baseline = integrals.loc[integrals["scenario"] == "baseline"]
    paired = baseline.pivot(index="fit_id", columns=["metric", "variant"], values="integral")
    paired = paired.reindex(
        columns=pd.MultiIndex.from_product([PROTEIN_INTEGRAL_POOLS, ("V1", "V3")])
    )
    values = paired.to_numpy()
    if paired.empty or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Protein-integral plots require complete V1/V3 pairs with finite positive AUCs.")
    titles = {
        "phosphorylated_ALK_total": "Total phosphorylated ALK\n(free + four complexes)",
        "pALK": "Free pALK",
        "PI3K_bound_pALK": "PI3K-bound pALK\n(PI3K + aPI3K complexes)",
        "Shc_bound_pALK": "Shc-bound pALK\n(Shc + pShc complexes)",
        "pAKT": "pAKT",
        "pERK": "pERK",
    }
    fig, axes = plt.subplots(2, 3, figsize=figure_size(FULL_WIDTH, 126.))
    fig.subplots_adjust(left=.10, right=.985, bottom=.12, top=.84, wspace=.36, hspace=.48)
    for index, (ax, metric) in enumerate(zip(axes.flat, PROTEIN_INTEGRAL_POOLS)):
        points = paired[metric].to_numpy()
        low, high = np.log10(points.min()), np.log10(points.max())
        padding = max((high - low) * .08, .08)
        limits = 10. ** np.array([low - padding, high + padding])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.plot(limits, limits, color=".55", linestyle="--", linewidth=.7, label="V1 = V3")
        ax.scatter(points[:, 0], points[:, 1], s=10, alpha=.65, edgecolors="none",
                   color="#3B948B", label="Parameter sets", zorder=3)
        ax.set(xlim=limits, ylim=limits, aspect="equal", title=titles[metric])
        # Include intermediate logarithmic ticks when a panel spans few decades.
        subs = (1, 2, 5) if high - low < 1.5 else (1,)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=subs, numticks=6))
            axis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False,
                                                            minor_thresholds=(np.inf, np.inf)))
            axis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", alpha=.15)
        if index >= 3:
            ax.set_xlabel("EML4::ALK V1 AUC")
        if index % 3 == 0:
            ax.set_ylabel("EML4::ALK V3 AUC")
    axes[0, 0].legend(loc="upper left", frameon=False, handlelength=1.2, borderpad=.2)
    add_panel_label(fig, "A")
    return _save(fig, output_dir / "Figure4A_protein_integrals", formats, dpi)


def plot_reaction_fluxes(
    fluxes: pd.DataFrame, output_dir: Path, *,
    pair_inhibition: float,
    reactions: Sequence[int] = (3, 6, 12, 15, 20, 23, 39, 44),
    figure_prefix: str = "FigureS6",
    formats: Sequence[str] = ("png", "pdf", "svg"), dpi: int = 300,
) -> list[Path]:
    """Compare baseline variants on the shared union of top pairs."""
    from .mechanistic_analysis import REACTION_LABELS

    if not reactions or len(set(reactions)) != len(reactions):
        raise ValueError("Flux panels require a nonempty sequence of unique reactions.")
    unknown = set(reactions) - set(REACTION_LABELS)
    if unknown:
        raise ValueError(f"Unknown flux reactions: {sorted(unknown)}")
    if fluxes.duplicated(["variant", "scenario", "condition", "reaction", "fit_id"]).any():
        raise ValueError("Duplicate reaction rate per fit.")
    fluxes = fluxes.loc[fluxes["scenario"] == "baseline"]
    if fluxes.empty:
        raise ValueError("Flux panels require baseline reaction fluxes.")
    fluxes = fluxes.loc[~fluxes["is_matched_control"]]
    if fluxes.empty:
        raise ValueError("Flux panels require inhibited conditions.")
    variants = sorted(fluxes["variant"].unique())
    ordering = (fluxes[["condition", "condition_order", "is_matched_control"]]
                .drop_duplicates().sort_values("condition_order"))
    categories = ordering["condition"].tolist()
    missing = set(reactions) - set(fluxes["reaction"])
    if missing:
        raise ValueError(f"Missing flux reactions for baseline: {sorted(missing)}")
    ncols = 2
    nrows = math.ceil(len(reactions) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=figure_size(FULL_WIDTH, 42 * nrows + 39),
                             squeeze=False, sharex=True, sharey=True)
    for index, (ax, reaction) in enumerate(zip(axes.flat, reactions)):
        col = index % ncols
        title = REACTION_LABELS[reaction]
        reaction_data = fluxes.loc[fluxes["reaction"] == reaction]
        _individuals_and_boxplots(ax, reaction_data, category="condition", categories=categories,
                                  value="matched_change_percent", variants=variants)
        ax.set_xticks(range(len(categories)), categories, rotation=55, ha="right", fontsize=FONT["tick"])
        color_target_labels(ax)
        ax.set_xlabel("")
        ax.set_ylabel("Change in flux (%)" if col == 0 else "")
        ax.set_title(textwrap.fill(f"R{reaction}: {title}", width=48), fontsize=FONT["heading"])
        ax.axhline(0, color=".5", linewidth=.8)
        omitted = int(reaction_data["matched_change_percent"].isna().sum())
        if omitted:
            ax.text(.02, .02, f"Undefined (zero reference): {omitted}",
                    transform=ax.transAxes, fontsize=FONT["legend"], color=".4")
    for ax in axes.flat[len(reactions):]:
        ax.set_visible(False)
    key = axes[0, 0].legend(loc="upper right", frameon=False, fontsize=FONT["legend"])
    for handle in key.legend_handles:
        handle.set_alpha(1)
        handle.set_sizes([14])
    fig.suptitle("Flux response to inhibition",
                 y=1 - 2 * MM / fig.get_figheight()).set_in_layout(False)
    fig.text(.5, 1 - 6.5 * MM / fig.get_figheight(),
             f"Pair-target inhibition: {100 * pair_inhibition:g}%",
             ha="center", va="top", fontsize=FONT["label"])
    add_pathway_legend(fig, y=5 * MM / fig.get_figheight(), targets=categories)
    fig.tight_layout(rect=(0, 8 * MM / fig.get_figheight(),
                           1, 1 - 11 * MM / fig.get_figheight()), h_pad=2.)
    return _save(fig, output_dir / f"{figure_prefix}_reaction_flux_change", formats, dpi)

"""Heatmaps of mean inhibition ranks and V3–V1 rank differences."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from .drug_prediction import target_pairs
from .perturbations import PredictionScenario, TARGET_EFFECTS
from .plotting import _rank_matrix, _save
from .publication_style import (
    FONT, FULL_WIDTH, MM, VARIANT_DIFFERENCE_CMAP, add_colorbar_end_labels, add_panel_label,
    add_pathway_legend, color_target_labels, figure_size,
)


def _comparison_matrices(
    summary: pd.DataFrame, scenarios: Sequence[PredictionScenario]
) -> dict[tuple[str, str], np.ndarray]:
    """Require complete, unique, finite pair ranks before creating any figure."""
    required = {"variant", "scenario", "target_a", "target_b", "mean_rank"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Rank comparison summary is missing columns: {sorted(missing)}")
    names = [scenario.name for scenario in scenarios]
    if not names or len(set(names)) != len(names):
        raise ValueError("Rank comparison scenarios must be nonempty and have unique names.")
    selected = summary.loc[summary["scenario"].isin(names)]
    if "model" in selected and selected["model"].nunique(dropna=False) != 1:
        raise ValueError("Rank comparisons require exactly one model.")
    if set(selected["variant"]) != {"V1", "V3"}:
        raise ValueError("Rank comparisons require both V1 and V3, with no other variants.")

    matrices = {}
    for scenario in scenarios:
        if not 0 <= scenario.alk_inhibition < 1:
            raise ValueError(f"Invalid ALK inhibition for scenario {scenario.name!r}.")
        expected = {frozenset(pair) for pair in target_pairs(scenario)}
        targets = _scenario_targets(scenario)
        for variant in ("V1", "V3"):
            group = selected.loc[
                (selected["scenario"] == scenario.name) & (selected["variant"] == variant)
            ]
            pairs = [frozenset(pair) for pair in
                     group[["target_a", "target_b"]].itertuples(index=False, name=None)]
            if len(set(pairs)) != len(pairs):
                raise ValueError(f"Duplicate target pairs for {variant}, {scenario.name}.")
            if set(pairs) != expected:
                raise ValueError(
                    f"Incomplete or unexpected target pairs for {variant}, {scenario.name}: "
                    f"expected {len(expected)}, found {len(pairs)} "
                    f"(missing {len(expected - set(pairs))}, unexpected {len(set(pairs) - expected)})."
                )
            ranks = group["mean_rank"].to_numpy(dtype=float)
            if not np.all(np.isfinite(ranks)):
                raise ValueError(f"Non-finite mean ranks for {variant}, {scenario.name}.")
            if np.any((ranks < 1) | (ranks > len(expected))):
                raise ValueError(f"Mean ranks outside [1, {len(expected)}] for {variant}, {scenario.name}.")
            matrices[variant, scenario.name] = _rank_matrix(group, targets, "mean_rank")
    return matrices


def _scenario_targets(scenario: PredictionScenario) -> tuple[str, ...]:
    """Return the targets present in each background in model order."""
    present = {target for pair in target_pairs(scenario) for target in pair}
    return tuple(target for target in TARGET_EFFECTS if target in present)


def _annotate_comparison(ax: plt.Axes, matrix: np.ndarray, image) -> None:
    """Choose text contrast from each cell's actual shared color scale."""
    for (row, col), value in np.ndenumerate(matrix):
        if not np.isfinite(value):
            continue
        rgb = np.asarray(image.cmap(image.norm(value))[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = float(np.dot(linear, [0.2126, 0.7152, 0.0722]))
        black_contrast = (luminance + 0.05) / 0.05
        white_contrast = 1.05 / (luminance + 0.05)
        ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=FONT["annotation"],
                color="black" if black_contrast >= white_contrast else "white")


def _heatmap(
    ax: plt.Axes, matrix: np.ndarray, targets: Sequence[str], norm: Normalize, cmap
):
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm)
    ax.set_xticks(range(len(targets)), targets, rotation=50, ha="right", fontsize=FONT["tick"])
    ax.set_yticks(range(len(targets)), targets, fontsize=FONT["tick"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    color_target_labels(ax)
    _annotate_comparison(ax, matrix, image)
    return image


def _comparison_grid(nrows: int, ncols: int) -> tuple[plt.Figure, np.ndarray, plt.Axes]:
    """Arrange square heatmaps with a shared colorbar and space for the pathway key."""
    column_gap, row_gap = 11.5, 12.5
    # Leave room for the rotated variant headings at the left edge.
    left = 15.5 if nrows > 1 else 11.0
    bottom, right = 19.0, 11.5
    top = 22.0 if nrows > 1 else 18.0
    side = (FULL_WIDTH - left - right - 3 * column_gap) / 4 if nrows > 1 else 37.0
    grid_width = ncols * side + (ncols - 1) * column_gap
    grid_height = nrows * side + (nrows - 1) * row_gap
    width, height = left + grid_width + right, bottom + grid_height + top
    fig = plt.figure(figsize=figure_size(width, height))
    axes = np.empty((nrows, ncols), dtype=object)
    for row in range(nrows):
        for col in range(ncols):
            axes[row, col] = fig.add_axes([
                (left + col * (side + column_gap)) / width,
                (bottom + (nrows - 1 - row) * (side + row_gap)) / height,
                side / width, side / height,
            ])
    # Keep end labels outside the matrix corners as well as the colorbar.
    inset = .5
    colorbar_ax = fig.add_axes([
        (left + grid_width + 1.5) / width, (bottom + inset) / height,
        1.5 / width, (grid_height - 2 * inset) / height,
    ])
    return fig, axes, colorbar_ax


def _background_headings(
    fig: plt.Figure, axes: np.ndarray, scenarios: Sequence[PredictionScenario]
) -> None:
    """Separate HRG groups, ALK column headings and outer variant row labels."""
    from matplotlib.lines import Line2D

    width, height = fig.get_size_inches() / MM
    top = axes[0, 0].get_position().y1
    for col, scenario in enumerate(scenarios):
        box = axes[0, col].get_position()
        fig.text((box.x0 + box.x1) / 2, top + 1.8 / height,
                 f"ALK inhibition: {100 * scenario.alk_inhibition:g}%",
                 ha="center", va="bottom", fontsize=FONT["heading"], fontweight="bold")
    # Group consecutive columns with the same HRG background. This also
    # supports callers plotting only one HRG group or a different column count.
    first = 0
    while first < len(scenarios):
        last = first
        while last + 1 < len(scenarios) and scenarios[last + 1].with_hrg == scenarios[first].with_hrg:
            last += 1
        left = axes[0, first].get_position().x0
        right = axes[0, last].get_position().x1
        line_y = top + 6.8 / height
        fig.add_artist(Line2D([left, right], [line_y, line_y],
                             transform=fig.transFigure, linewidth=.6, color=".2"))
        fig.text((left + right) / 2, top + 8.0 / height,
                 "with HRG" if scenarios[first].with_hrg else "w/o HRG",
                 ha="center", va="bottom", fontsize=FONT["heading"], fontweight="bold")
        first = last + 1

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row, variant in enumerate(("V1", "V3")):
        ax = axes[row, 0]
        tick_left = min(label.get_window_extent(renderer).x0
                        for label in ax.get_yticklabels() if label.get_visible())
        label_left = fig.transFigure.inverted().transform((tick_left, 0))[0]
        box = ax.get_position()
        fig.text(label_left - .8 / width, (box.y0 + box.y1) / 2, variant,
                 ha="right", va="center", rotation=90, fontsize=FONT["variant"], fontweight="bold")

def plot_rank_comparisons(
    prediction_summary: pd.DataFrame,
    output_dir: Path,
    *,
    scenarios: Sequence[PredictionScenario],
    pair_inhibition: float,
    figure_prefix: str = "Figure4",
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Compare mean ranks across variants and backgrounds on shared color scales.

    Columns follow ``scenarios``; fixed-ALK backgrounds omit pALK. Difference
    panels show V3 minus V1 for backgrounds without HRG. Saved mean ranks
    are used directly, without reranking or normalization.
    """
    scenarios = tuple(scenarios)
    matrices = _comparison_matrices(prediction_summary, scenarios)
    ncols = len(scenarios)
    full_pair_count = len(TARGET_EFFECTS) * (len(TARGET_EFFECTS) - 1) // 2
    rank_norm = Normalize(vmin=1, vmax=full_pair_count)
    rank_cmap = plt.get_cmap("viridis_r").copy()
    rank_cmap.set_bad("#e2e2e2")
    fig, axes, colorbar_ax = _comparison_grid(2, ncols)
    for row, variant in enumerate(("V1", "V3")):
        for col, scenario in enumerate(scenarios):
            ax = axes[row, col]
            image = _heatmap(ax, matrices[variant, scenario.name],
                             _scenario_targets(scenario), rank_norm, rank_cmap)
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Mean inhibition rank (1 = lowest viability)")
    colorbar.set_ticks([1, 10, 20, 30, 40, 50, full_pair_count])
    # Keep the longer endpoint words clear of the final protein tick labels.
    add_colorbar_end_labels(colorbar, top="Weak", bottom="Strong", ha="left")
    fig.suptitle("Mean inhibition rank", y=1 - 2 * MM / fig.get_figheight(), fontsize=FONT["title"])
    fig.text(.5, 1 - 6.5 * MM / fig.get_figheight(),
             f"Pair-target inhibition: {100 * pair_inhibition:g}%",
             ha="center", va="top", fontsize=FONT["label"])
    _background_headings(fig, axes, scenarios)
    add_pathway_legend(fig, y=5 * MM / fig.get_figheight())
    add_panel_label(fig, "A")
    paths = _save(fig, output_dir / f"{figure_prefix}A_rank_heatmap_comparison", formats, dpi)

    difference_scenarios = tuple(scenario for scenario in scenarios if not scenario.with_hrg)
    if not difference_scenarios:
        return paths
    differences = {scenario.name: matrices["V3", scenario.name] - matrices["V1", scenario.name]
                   for scenario in difference_scenarios}
    limit = max(float(np.nanmax(np.abs(matrix))) for matrix in differences.values())
    # An all-zero difference still needs a readable, symmetric colorbar.
    difference_norm = Normalize(vmin=-max(limit, 1.0), vmax=max(limit, 1.0))
    difference_cmap = plt.get_cmap(VARIANT_DIFFERENCE_CMAP).copy()
    difference_cmap.set_bad("#e2e2e2")
    ncols = len(difference_scenarios)
    fig, axes, colorbar_ax = _comparison_grid(1, ncols)
    for col, scenario in enumerate(difference_scenarios):
        ax = axes[0, col]
        image = _heatmap(ax, differences[scenario.name], _scenario_targets(scenario),
                         difference_norm, difference_cmap)
        ax.set_title(f"ALK inhibition: {100 * scenario.alk_inhibition:g}%",
                     fontsize=FONT["heading"], fontweight="bold", pad=4)
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Mean inhibition-rank difference (V3 − V1)")
    # Positive V3 - V1 means the smaller (stronger) inhibition rank is V1.
    add_colorbar_end_labels(colorbar, top="V1", bottom="V3")
    fig.suptitle("Mean inhibition-rank difference (V3 − V1)", y=1 - 2 * MM / fig.get_figheight(), fontsize=FONT["title"])
    fig.text(.5, 1 - 6.5 * MM / fig.get_figheight(),
             f"Pair-target inhibition: {100 * pair_inhibition:g}%",
             ha="center", va="top", fontsize=FONT["label"])
    add_pathway_legend(fig, y=5 * MM / fig.get_figheight())
    add_panel_label(fig, "B")
    paths.extend(_save(fig, output_dir / f"{figure_prefix}B_rank_difference_comparison", formats, dpi))
    return paths

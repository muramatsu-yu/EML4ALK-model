"""Figures comparing target-pair inhibition ranks across variants and backgrounds."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from .drug_prediction import target_pairs
from .perturbations import PredictionScenario, TARGET_EFFECTS
from .plotting import _rank_matrix, _save_numbered_figure
from .publication_style import (
    FONT, FULL_WIDTH, MM, VARIANT_DIFFERENCE_CMAP, add_colorbar_end_labels,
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


def _heatmap(
    ax: plt.Axes, matrix: np.ndarray, targets: Sequence[str], norm: Normalize, cmap,
):
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm)
    ax.set_xticks(range(len(targets)), targets, rotation=90, ha="center", fontsize=5.5)
    ax.set_yticks(range(len(targets)), targets, fontsize=5.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    color_target_labels(ax)
    return image


def _comparison_grid(nrows: int, nstrengths: int):
    """Share tick labels within an ALK background to fit six square matrices."""
    width = FULL_WIDTH
    left, right, gap, block_gap = 17., 13.5, 1.4, 11.5
    bottom, top, row_gap = 16.5, 17., 2.
    side = (width - left - right - block_gap - 2 * (nstrengths - 1) * gap) / (2 * nstrengths)
    grid_height = nrows * side + (nrows - 1) * row_gap
    height = bottom + grid_height + top
    fig = plt.figure(figsize=figure_size(width, height))
    axes = np.empty((nrows, 2 * nstrengths), dtype=object)
    for row, col in np.ndindex(axes.shape):
        xpos = left + col * (side + gap) + (block_gap - gap if col >= nstrengths else 0)
        ypos = bottom + (nrows - 1 - row) * (side + row_gap)
        axes[row, col] = fig.add_axes([xpos / width, ypos / height, side / width, side / height])
    colorbar_ax = fig.add_axes([(width - right + 2) / width, bottom / height,
                                1.5 / width, grid_height / height])
    return fig, axes, colorbar_ax


def _headings(fig, axes, strengths, backgrounds):
    from matplotlib.lines import Line2D

    width, height = fig.get_size_inches() / MM
    top = axes[0, 0].get_position().y1
    stub = 3. / width
    strength_y = top + 3.5 / height
    label_right = axes[0, 0].get_position().x0 + 3.5 / width
    fig.text(label_right, strength_y, "Per-target\ninhibition",
             ha="right", va="center",
             fontsize=FONT["label"])
    for group, background in enumerate(backgrounds):
        first = group * len(strengths)
        left, right = axes[0, first].get_position().x0, axes[0, first + len(strengths)-1].get_position().x1
        ypos = top + 7.5 / height
        fig.add_artist(Line2D([left, right], [ypos, ypos], transform=fig.transFigure,
                              linewidth=.6, color=".2"))
        name = "w/o ALKi" if background.alk_inhibition == 0 else f"with ALKi ({100 * background.alk_inhibition:g}%)"
        fig.text((left + right) / 2, ypos + .6 / height, name, ha="center", va="bottom",
                 fontsize=FONT["heading"], fontweight="bold")
        for idx, strength in enumerate(strengths):
            box = axes[0, first + idx].get_position()
            fig.text((box.x0 + box.x1) / 2, strength_y, f"{100 * strength:g}%",
                     ha="center", va="center", fontsize=FONT["heading"], fontweight="bold")
    if len(axes) == 2:
        for row, variant in enumerate(("V1", "V3")):
            box = axes[row, 0].get_position()
            fig.text(stub, (box.y0 + box.y1) / 2, variant, ha="center", va="center",
                     rotation=90, fontsize=FONT["variant"], fontweight="bold")


def plot_rank_comparisons(
    summaries: dict[float, pd.DataFrame], output_dir: Path, *,
    scenarios: Sequence[PredictionScenario], model_name: str = "hill",
    formats: Sequence[str] = ("png", "pdf", "svg"), dpi: int = 300,
) -> list[Path]:
    """Compare no-HRG backgrounds across three strengths in Figure 5A/B for each model."""
    backgrounds = sorted((item for item in scenarios if not item.with_hrg),
                         key=lambda item: item.alk_inhibition)
    if len(backgrounds) != 2 or backgrounds[0].alk_inhibition != 0 or backgrounds[1].alk_inhibition <= 0:
        raise ValueError("Rank comparisons require no-HRG backgrounds with and without ALK inhibition.")
    strengths = sorted(summaries)
    if len(strengths) != 3:
        raise ValueError("Rank comparisons require three distinct target-pair inhibition levels.")
    matrices = {strength: _comparison_matrices(summaries[strength], backgrounds) for strength in strengths}
    pairs = len(TARGET_EFFECTS) * (len(TARGET_EFFECTS) - 1) // 2
    differences = {(strength, bg.name): matrices[strength]["V3", bg.name] - matrices[strength]["V1", bg.name]
                   for strength in strengths for bg in backgrounds}
    limit = max(1., *(float(np.nanmax(np.abs(matrix))) for matrix in differences.values()))
    paths = []
    for panel, title, nrows, norm, palette, stem in (
        ("A", "Mean inhibition rank", 2, Normalize(1, pairs), "viridis_r", "rank_heatmap_comparison"),
        ("B", "Mean inhibition-rank difference (V3 − V1)", 1, Normalize(-limit, limit),
         VARIANT_DIFFERENCE_CMAP, "rank_difference_comparison"),
    ):
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#e2e2e2")
        fig, axes, cax = _comparison_grid(nrows, len(strengths))
        for row, col in np.ndindex(axes.shape):
            bg = backgrounds[col // len(strengths)]
            strength = strengths[col % len(strengths)]
            matrix = (matrices[strength][("V1", "V3")[row], bg.name] if panel == "A"
                      else differences[strength, bg.name])
            ax = axes[row, col]
            image = _heatmap(ax, matrix, _scenario_targets(bg), norm, cmap)
            ax.tick_params(axis="y", labelleft=col % len(strengths) == 0, left=col % len(strengths) == 0)
            ax.tick_params(axis="x", labelbottom=row == nrows - 1, bottom=row == nrows - 1)
        _headings(fig, axes, strengths, backgrounds)
        colorbar = fig.colorbar(image, cax=cax)
        if panel == "A":
            colorbar.set_ticks([1, 10, 20, 30, 40, 50, pairs])
            colorbar.set_label("Mean rank")
            add_colorbar_end_labels(colorbar, top="Weak", bottom="Strong", ha="left")
        else:
            colorbar.set_label("V3 − V1")
            add_colorbar_end_labels(colorbar, top="V1", bottom="V3")
        fig.suptitle(title, y=1 - 1.5 * MM / fig.get_figheight(), fontsize=FONT["title"])
        add_pathway_legend(fig, y=5 * MM / fig.get_figheight())
        paths.extend(_save_numbered_figure(fig, output_dir, stem, formats, dpi, number=f"Figure5{panel}"))
    return paths

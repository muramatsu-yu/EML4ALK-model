"""Reaction-activity maps with shared scales for the two ALK conditions.

Ribbons show reaction activity along signalling routes, not conserved material
flow. Calculations and paired summaries live in mechanistic_analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .plotting import _save
from .publication_style import FONT, FULL_WIDTH, VARIANT_DIFFERENCE_CMAP, add_panel_label, figure_size

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd


TITLES = {"untreated": "Untreated", "alk_inhibition_80": "80% virtual ALK inhibition"}
FIGURE_NAMES = {
    "untreated": "Figure3A_reaction_activity_untreated",
    "alk_inhibition_80": "Figure3B_reaction_activity_alk_inhibition_80",
}
MAX_WIDTH = 0.34
# Higher V3 activity is blue; the rank-difference heatmap keeps its direction.
CMAP = plt.get_cmap(VARIANT_DIFFERENCE_CMAP).reversed()

NODES = {
    "pErbB1 + PI3K": (0.65, 4.60),
    "pErbB1:PI3K": (2.03, 4.60),
    "pErbB1:aPI3K": (3.41, 4.60),
    "pErbB2/3 + PI3K": (0.65, 3.35),
    "pErbB2/3:PI3K": (2.03, 3.35),
    "pErbB2/3:aPI3K": (3.41, 3.35),
    "pALK + PI3K": (0.65, 2.10),
    "pALK:PI3K": (2.03, 2.10),
    "pALK:aPI3K": (3.41, 2.10),
    "aPI3K": (4.79, 3.35),
    "PIP3": (6.17, 3.35),
    "pAKT": (7.55, 3.35),
    "pALK + Shc": (0.65, -0.05),
    "pALK:Shc": (2.03, -0.05),
    "pALK:pShc": (3.41, -0.05),
    "pShc:GS": (4.79, -0.05),
    "Ras-GTP": (6.17, -0.05),
    "aRaf": (7.55, -0.05),
    "pMEK": (8.93, -0.05),
    "pERK": (10.31, -0.05),
    "pErbB1 + Shc": (0.65, -1.30),
    "pErbB1:Shc": (2.03, -1.30),
    "pErbB1:pShc": (3.41, -1.30),
    "pErbB2/3 + Shc": (0.65, -2.35),
    "pErbB2/3:Shc": (2.03, -2.35),
    "pErbB2/3:pShc": (3.41, -2.35),
}
EDGES = {
    3: ("pErbB1 + PI3K", "pErbB1:PI3K"),
    4: ("pErbB1:PI3K", "pErbB1:aPI3K"),
    5: ("pErbB1:aPI3K", "aPI3K"),
    12: ("pErbB2/3 + PI3K", "pErbB2/3:PI3K"),
    13: ("pErbB2/3:PI3K", "pErbB2/3:aPI3K"),
    14: ("pErbB2/3:aPI3K", "aPI3K"),
    20: ("pALK + PI3K", "pALK:PI3K"),
    21: ("pALK:PI3K", "pALK:aPI3K"),
    22: ("pALK:aPI3K", "aPI3K"),
    42: ("aPI3K", "PIP3"),
    44: ("PIP3", "pAKT"),
    23: ("pALK + Shc", "pALK:Shc"),
    24: ("pALK:Shc", "pALK:pShc"),
    25: ("pALK:pShc", "pShc:GS"),
    32: ("pShc:GS", "Ras-GTP"),
    35: ("Ras-GTP", "aRaf"),
    37: ("aRaf", "pMEK"),
    39: ("pMEK", "pERK"),
    6: ("pErbB1 + Shc", "pErbB1:Shc"),
    7: ("pErbB1:Shc", "pErbB1:pShc"),
    8: ("pErbB1:pShc", "pShc:GS"),
    15: ("pErbB2/3 + Shc", "pErbB2/3:Shc"),
    16: ("pErbB2/3:Shc", "pErbB2/3:pShc"),
    17: ("pErbB2/3:pShc", "pShc:GS"),
}

def node_width(name):
    return 1.08 if len(name) > 11 else (0.99 if len(name) > 8 else 0.82)


def node_label(name):
    # Keep the longer receptor-complex names readable at manuscript width.
    if name.startswith("pErbB"):
        return name.replace(" + ", "\n+ ").replace(":", ":\n")
    return name


def ribbon(ax, x0, y0, x1, y1, h, color):
    mid = (x0 + x1) / 2
    tip = 0.08
    verts = [
        (x0, y0 + h / 2),
        (mid, y0 + h / 2),
        (mid, y1 + h / 2),
        (x1 - tip, y1 + h / 2),
        (x1, y1),
        (x1 - tip, y1 - h / 2),
        (mid, y1 - h / 2),
        (mid, y0 - h / 2),
        (x0, y0 - h / 2),
        (x0, y0 + h / 2),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(
        PathPatch(
            MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=2
        )
    )


def draw_map(summary, condition, width_max, colour_limit):
    d = summary[summary.condition.eq(condition)].set_index("reaction_id")
    norm = Normalize(-colour_limit, colour_limit)
    fig, ax = plt.subplots(figsize=figure_size(FULL_WIDTH, FULL_WIDTH * 8.55 / 13.3))
    ax.text(
        0.23,
        5.55,
        "ALK / ErbB → PI3K → AKT",
        fontsize=FONT["tick"],
        weight="bold",
        color="#263B49",
    )
    ax.text(
        0.23,
        0.82,
        "ALK / ErbB → GS → ERK",
        fontsize=FONT["tick"],
        weight="bold",
        color="#263B49",
    )
    for rid, (source, target) in EDGES.items():
        row = d.loc[rid]
        x0, y0 = NODES[source]
        x1, y1 = NODES[target]
        x0 += node_width(source) / 2 + 0.015
        x1 -= node_width(target) / 2 + 0.015
        if rid in (8, 17):
            y1 -= 0.075 if rid == 8 else 0.14
        elif rid in (5, 22):
            y1 += 0.10 if rid == 5 else -0.10
        colour = CMAP(norm(row.log2_median_paired_ratio))
        ribbon(
            ax,
            x0,
            y0,
            x1,
            y1,
            MAX_WIDTH * np.sqrt(row.pooled_median_activity / width_max),
            colour,
        )
        tx, ty = (x0 + x1) / 2, (y0 + y1) / 2 + 0.46
        if rid in (8, 17):
            # Keep both converging ErbB links visible behind their labels.
            tx, ty = 4.60, y0 + 0.23
        if rid in (5, 14, 22):
            tx, ty = 4.12, {5: 4.40, 14: 3.73, 22: 2.36}[rid]
        ax.text(
            tx,
            ty,
            f"R{rid}\n{row.median_paired_ratio:.2f}×",
            ha="center",
            va="center",
            fontsize=FONT["tick"],
            color="#263B49",
            linespacing=1.1,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.95),
            zorder=5,
        )
    for name, (x, y) in NODES.items():
        label = node_label(name)
        height = 0.52 if "\n" in label else 0.32
        w = node_width(name)
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - height / 2),
                w,
                height,
                boxstyle="round,pad=0.035,rounding_size=0.04",
                facecolor="white",
                edgecolor="#8A969F",
                linewidth=0.85,
                zorder=4,
            )
        )
        ax.text(
            x, y, label, ha="center", va="center", fontsize=FONT["tick"], color="#263B49", zorder=5
        )

    # Keep the colour key aligned with the fixed network layout.
    left, right, bottom, top = 6.0, 10.6, 4.65, 4.86
    ax.imshow(
        np.linspace(-colour_limit, colour_limit, 256)[None, :],
        extent=(left, right, bottom, top),
        cmap=CMAP,
        norm=norm,
        aspect="auto",
    )
    ax.text(
        (left + right) / 2,
        5.55,
        "Colour + labels: paired V3 / V1 activity",
        ha="center",
        fontsize=FONT["tick"],
    )
    for value in np.linspace(-colour_limit, colour_limit, 5):
        x = left + (value + colour_limit) / (2 * colour_limit) * (right - left)
        ax.plot([x, x], [bottom, bottom - 0.06], color="#637581", lw=0.5)
        ax.text(x, bottom - 0.18, f"{2**value:g}×", ha="center", va="top", fontsize=FONT["tick"])
    ax.text(left, 4.10, "Lower in V3", ha="left", fontsize=FONT["tick"], color=CMAP(0.0))
    ax.text(right, 4.10, "Higher in V3", ha="right", fontsize=FONT["tick"], color=CMAP(1.0))
    ax.text(
        8.2,
        -0.55,
        "Width: square root of pooled median activity",
        ha="center",
        fontsize=FONT["tick"],
        color="#637581",
    )
    # Use round examples that fit within the map's width scale.
    legend_scale = 10 ** np.floor(np.log10(width_max / 30))
    for value, x in zip(np.array([1, 10, 30]) * legend_scale, [6.5, 8, 9.5]):
        ribbon(
            ax,
            x,
            -0.99,
            x + 0.6,
            -0.99,
            MAX_WIDTH * np.sqrt(value / width_max),
            "#637581",
        )
        ax.text(x + 0.3, -1.35, f"{value:g}", ha="center", fontsize=FONT["tick"], color="#637581")
    ax.set(xlim=(-0.2, 11), ylim=(-2.73, 5.95))
    ax.axis("off")
    fig.suptitle(
        f"Variant differences along signalling routes  |  {TITLES[condition]}",
        x=0.04,
        ha="left",
        fontsize=7.5,
        weight="bold",
        color="#263B49",
    )
    fig.subplots_adjust(left=0.025, right=0.995, top=0.91, bottom=0.06)
    add_panel_label(fig, "A" if condition == "untreated" else "B")
    return fig



def plot_reaction_activity_maps(
    summary: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Draw both conditions using one width and colour scale for this model."""
    selected = summary.loc[
        summary.condition.isin(TITLES) & summary.reaction_id.isin(EDGES)
    ]
    if selected.duplicated(["condition", "reaction_id"]).any():
        raise ValueError("Duplicate reaction-activity summaries; plot one model at a time.")
    for condition in TITLES:
        if set(selected.loc[selected.condition.eq(condition), "reaction_id"]) != set(EDGES):
            raise ValueError(f"Missing mapped reactions for {condition}.")
    values = selected[["pooled_median_activity", "median_paired_ratio", "log2_median_paired_ratio"]]
    if not np.isfinite(values.to_numpy()).all() or (values.iloc[:, :2] <= 0).any().any():
        raise ValueError("Activity maps require positive activities and finite paired log-ratios.")
    width_max = float(selected.pooled_median_activity.max())
    colour_limit = max(2.0, float(np.ceil(selected.log2_median_paired_ratio.abs().max())))
    paths = []
    for condition, filename in FIGURE_NAMES.items():
        fig = draw_map(selected, condition, width_max, colour_limit)
        paths.extend(_save(fig, Path(output_dir) / filename, formats, dpi))
    return paths

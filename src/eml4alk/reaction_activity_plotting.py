"""Reaction-activity maps with shared scales for the two ALK conditions.

Ribbons show reaction activity along signalling routes, not conserved material
flow. Box outlines echo the single incoming reaction, or the outgoing reaction
for a route's starting box. Shared pools with multiple incoming reactions stay
neutral. Box fills are pale versions of the outlines; they do not encode
protein abundance or causal control. Calculations and paired summaries live
in mechanistic_analysis.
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
    "pErbB1 + PI3K": (0.65, 5.40),
    "pErbB1:PI3K": (2.03, 5.40),
    "pErbB1:aPI3K": (3.41, 5.40),
    "pErbB2/3 + PI3K": (0.65, 3.95),
    "pErbB2/3:PI3K": (2.03, 3.95),
    "pErbB2/3:aPI3K": (3.41, 3.95),
    "pALK + PI3K": (0.65, 2.50),
    "pALK:PI3K": (2.03, 2.50),
    "pALK:aPI3K": (3.41, 2.50),
    "aPI3K": (5.79, 3.95),
    "PIP3": (7.17, 3.95),
    "pAKT": (8.55, 3.95),
    "pALK + Shc": (0.65, 0.00),
    "pALK:Shc": (2.03, 0.00),
    "pALK:pShc": (3.41, 0.00),
    "pShc:GS": (5.79, 0.00),
    "Ras-GTP": (7.17, 0.00),
    "aRaf": (8.55, 0.00),
    "pMEK": (9.93, 0.00),
    "pERK": (11.31, 0.00),
    "pErbB1 + Shc": (0.65, -1.45),
    "pErbB1:Shc": (2.03, -1.45),
    "pErbB1:pShc": (3.41, -1.45),
    "pErbB2/3 + Shc": (0.65, -2.90),
    "pErbB2/3:Shc": (2.03, -2.90),
    "pErbB2/3:pShc": (3.41, -2.90),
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


def node_colours(name, summary, norm):
    """Echo an unambiguous adjacent reaction without aggregating shared inputs."""
    incoming = [rid for rid, (_, target) in EDGES.items() if target == name]
    adjacent = incoming or [rid for rid, (source, _) in EDGES.items() if source == name]
    if len(adjacent) != 1:
        return "#F5F6F7", "#8A969F"
    colour = np.asarray(CMAP(norm(summary.loc[adjacent[0], "log2_median_paired_ratio"])))
    fill = .38 * colour[:3] + .62  # Blend with white to preserve label contrast.
    return fill, colour


def pathway_bracket(ax, bottom, top, label):
    """Group the three receptor routes leading into each signalling pathway."""
    x, cap = -.18, .15
    ax.plot([x+cap, x, x, x+cap], [top, top, bottom, bottom],
            color="#637581", linewidth=.9, solid_capstyle="round")
    ax.text(x-.32, (top+bottom)/2, label, rotation=90,
            ha="center", va="center", fontsize=FONT["tick"],
            weight="bold", color="#263B49")


def ribbon(ax, x0, y0, x1, y1, h, color, *, departure_fraction=0.0):
    # Leave a horizontal departure beneath the label before a branch bends.
    departure = x0 + departure_fraction * (x1 - x0)
    mid = (departure + x1) / 2
    tip = 0.08
    verts = [
        (x0, y0 + h / 2),
        (departure, y0 + h / 2),
        (mid, y0 + h / 2),
        (mid, y1 + h / 2),
        (x1 - tip, y1 + h / 2),
        (x1, y1),
        (x1 - tip, y1 - h / 2),
        (mid, y1 - h / 2),
        (mid, y0 - h / 2),
        (departure, y0 - h / 2),
        (x0, y0 - h / 2),
        (x0, y0 + h / 2),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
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
    fig, ax = plt.subplots(figsize=figure_size(FULL_WIDTH, FULL_WIDTH * 10.6 / 13.3))
    ax.text(
        0.23,
        6.55,
        "ALK / ErbB → PI3K → AKT",
        fontsize=FONT["tick"],
        weight="bold",
        color="#263B49",
    )
    ax.text(
        0.23,
        1.10,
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
            departure_fraction=.72 if not np.isclose(y0, y1) else 0.0,
        )
        # One rule for every reaction: centred above the departure row.
        tx, ty = (x0 + x1) / 2, y0 + .60
        ax.text(
            tx,
            ty,
            f"R{rid}\n{row.median_paired_ratio:.2f}×",
            gid=f"reaction-label-{rid}",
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
        fill, outline = node_colours(name, d, norm)
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - height / 2),
                w,
                height,
                boxstyle="round,pad=0.035,rounding_size=0.04",
                facecolor=fill,
                edgecolor=outline,
                linewidth=1.05,
                zorder=4,
            )
        )
        ax.text(
            x, y, label, ha="center", va="center", fontsize=FONT["tick"], color="#263B49", zorder=5
        )

    pathway_bracket(ax, 2.15, 5.78, "PI3K/AKT signalling")
    pathway_bracket(ax, -3.25, .35, "RAS/MAPK signalling")

    # Keep the colour key aligned with the fixed network layout.
    left, right, bottom, top = 7.0, 11.6, 5.55, 5.76
    ax.imshow(
        np.linspace(-colour_limit, colour_limit, 256)[None, :],
        extent=(left, right, bottom, top),
        cmap=CMAP,
        norm=norm,
        aspect="auto",
    )
    ax.text(
        (left + right) / 2,
        6.55,
        "Colour + labels: paired V3 / V1 activity",
        ha="center",
        fontsize=FONT["tick"],
    )
    for value in np.linspace(-colour_limit, colour_limit, 5):
        x = left + (value + colour_limit) / (2 * colour_limit) * (right - left)
        ax.plot([x, x], [bottom, bottom - 0.06], color="#637581", lw=0.5)
        ax.text(x, bottom - 0.18, f"{2**value:g}×", ha="center", va="top", fontsize=FONT["tick"])
    ax.text(left, 4.98, "Lower in V3", ha="left", fontsize=FONT["tick"], color=CMAP(0.0))
    ax.text(right, 4.98, "Higher in V3", ha="right", fontsize=FONT["tick"], color=CMAP(1.0))
    ax.text(
        9.2,
        -0.85,
        "Width: square root of pooled median activity",
        ha="center",
        fontsize=FONT["tick"],
        color="#637581",
    )
    # Use round examples that fit within the map's width scale.
    legend_scale = 10 ** np.floor(np.log10(width_max / 30))
    for value, x in zip(np.array([1, 10, 30]) * legend_scale, [7.5, 9, 10.5]):
        ribbon(
            ax,
            x,
            -1.29,
            x + 0.6,
            -1.29,
            MAX_WIDTH * np.sqrt(value / width_max),
            "#637581",
        )
        ax.text(x + 0.3, -1.75, f"{value:g}", ha="center", fontsize=FONT["tick"], color="#637581")
    ax.set(xlim=(-.85, 12), ylim=(-3.45, 6.95))
    ax.axis("off")
    fig.suptitle(
        f"Variant differences along signalling routes  |  {TITLES[condition]}",
        x=0.04,
        ha="left",
        fontsize=7.5,
        weight="bold",
        color="#263B49",
    )
    fig.text(.04, .045,
             "Box colours echo adjacent reaction activity; shared pools are neutral.\n"
             "Pale fills aid reading; box colour does not measure protein abundance or causal control.",
             fontsize=FONT["tick"], color="#637581", va="center")
    fig.subplots_adjust(left=0.025, right=0.995, top=0.91, bottom=0.11)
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

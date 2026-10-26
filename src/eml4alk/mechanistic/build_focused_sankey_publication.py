#!/usr/bin/env python3
"""Vector redesign of the existing focused activity map; no changed values.

Writes a separate publication draft, preserving the existing interactive Sankey,
source-value tables. Link layout expresses signalling
influence, not conserved mass transfer; median widths need not form one fit.
"""

from .paths import REPOSITORY, OUTPUTS
from .figures import save_figure
import hashlib
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..publication_style import configure_publication_style as configure_arial

configure_arial()
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, FancyBboxPatch
import pandas as pd

ROOT = REPOSITORY
SOURCE = OUTPUTS / "reaction_flux/sankey_flux_width_candidates.csv"
OUT = OUTPUTS / "mechanistic_consistency"
WIDTH = "candidate_width_median_integrated_absolute_net_activity"
FOCUSED = (3, 4, 5, 8, 12, 13, 14, 17, 20, 21, 22, 23, 24, 25, 32, 35, 37, 39, 42, 44)
CONDITIONS = ("untreated", "alk_inhibition_80")
COLORS = {"alk": "#4D91B3", "akt": "#299D8F", "erk": "#D99142", "erb": "#9270AB"}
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
    "pALK + Shc": (0.65, 0.85),
    "pALK:Shc": (2.03, 0.85),
    "pALK:pShc": (3.41, 0.85),
    "pShc:GS": (4.79, 0.85),
    "Ras-GTP": (6.17, 0.85),
    "aRaf": (7.55, 0.85),
    "pMEK": (8.93, 0.85),
    "pERK": (10.31, 0.85),
    "pErbB1:pShc": (2.65, -0.13),
    "pErbB2/3:pShc": (2.65, -0.75),
}
EDGES = {
    3: ("pErbB1 + PI3K", "pErbB1:PI3K", "erb"),
    4: ("pErbB1:PI3K", "pErbB1:aPI3K", "erb"),
    5: ("pErbB1:aPI3K", "aPI3K", "erb"),
    12: ("pErbB2/3 + PI3K", "pErbB2/3:PI3K", "erb"),
    13: ("pErbB2/3:PI3K", "pErbB2/3:aPI3K", "erb"),
    14: ("pErbB2/3:aPI3K", "aPI3K", "erb"),
    20: ("pALK + PI3K", "pALK:PI3K", "alk"),
    21: ("pALK:PI3K", "pALK:aPI3K", "alk"),
    22: ("pALK:aPI3K", "aPI3K", "alk"),
    42: ("aPI3K", "PIP3", "akt"),
    44: ("PIP3", "pAKT", "akt"),
    23: ("pALK + Shc", "pALK:Shc", "alk"),
    24: ("pALK:Shc", "pALK:pShc", "alk"),
    25: ("pALK:pShc", "pShc:GS", "alk"),
    32: ("pShc:GS", "Ras-GTP", "erk"),
    35: ("Ras-GTP", "aRaf", "erk"),
    37: ("aRaf", "pMEK", "erk"),
    39: ("pMEK", "pERK", "erk"),
    8: ("pErbB1:pShc", "pShc:GS", "erb"),
    17: ("pErbB2/3:pShc", "pShc:GS", "erb"),
}


def node_width(name):
    return 1.08 if len(name) > 11 else (0.99 if len(name) > 8 else 0.82)


def node_label(name):
    # Keep the longer receptor-complex names readable at manuscript width.
    if name.startswith("pErbB") and "PI3K" in name:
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
        MPath.MOVETO,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.LINETO,
        MPath.LINETO,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CLOSEPOLY,
    ]
    ax.add_patch(
        PathPatch(
            MPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.77, zorder=2
        )
    )


def panel(ax, d, variant, scale, letter):
    by_id = d.set_index("reaction_id")
    ax.text(-0.12, 5.65, letter, fontsize=13, weight="bold", color="#263B49")
    ax.text(
        0.23,
        5.65,
        variant,
        fontsize=14,
        weight="bold",
        color="#2878A4" if variant == "V1" else "#C94B57",
    )
    ax.text(
        0.23,
        5.25,
        "ALK / ERBB → PI3K → AKT",
        fontsize=9,
        weight="bold",
        color=COLORS["akt"],
    )
    ax.text(
        0.23,
        1.34,
        "ALK / ERBB → shared GS → ERK",
        fontsize=9,
        weight="bold",
        color=COLORS["erk"],
    )
    for rid, (source, target, group) in EDGES.items():
        row = by_id.loc[rid]
        x0, y0 = NODES[source]
        x1, y1 = NODES[target]
        x0 += node_width(source) / 2 + 0.015
        x1 -= node_width(target) / 2 + 0.015
        h = max(0.013, 0.34 * row[WIDTH] / scale)
        if rid in (8, 17):
            # Separate input ports: avoid suggesting a mass-balanced merger.
            y1 -= 0.075 if rid == 8 else 0.14
        elif rid in (5, 22):
            y1 += 0.10 if rid == 5 else -0.10
        ribbon(ax, x0, y0, x1, y1, h, COLORS[group])
        star = "*" if row.fraction_fits_sign_reversing > 0 else ""
        if rid in (8, 17):
            tx = x0 + 0.25
            ty = y0 + 0.21
        else:
            tx = (x0 + x1) / 2
            ty = (y0 + y1) / 2 + 0.30
        ax.text(
            tx,
            ty,
            f"R{rid}{star}",
            ha="center",
            va="center",
            fontsize=7.5,
            color="#51616D",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9),
            zorder=5,
        )
    for name, (x, y) in NODES.items():
        if name in ("pAKT", "PIP3", "aPI3K"):
            color = COLORS["akt"]
        elif name in ("pShc:GS", "Ras-GTP", "aRaf", "pMEK", "pERK"):
            color = COLORS["erk"]
        elif name.startswith("pErbB"):
            color = COLORS["erb"]
        else:
            color = COLORS["alk"]
        w = node_width(name)
        label = node_label(name)
        height = 0.52 if "\n" in label else 0.32
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - height / 2),
                w,
                height,
                boxstyle="round,pad=0.035,rounding_size=0.04",
                facecolor="white",
                edgecolor=color,
                linewidth=0.85,
                zorder=4,
            )
        )
        ax.text(
            x, y, label, ha="center", va="center", fontsize=8, color="#263B49", zorder=5
        )
    ax.text(0.25, -0.5, "ERBB inputs", fontsize=8, color=COLORS["erb"], weight="bold")
    ax.text(
        6.6,
        -0.13,
        "Widths show activity.\nOutput control is tested separately.",
        fontsize=9,
        color="#637581",
        linespacing=1.6,
    )
    ax.set(xlim=(-0.2, 11), ylim=(-1.12, 6.05))
    ax.axis("off")


def render_figure(d, condition, scale):
    """Shared focused layout for publication and readout-annotated exports."""
    fig, axes = plt.subplots(2, 1, figsize=(13.3, 12.4))
    for ax, variant, letter in zip(axes, ("V1", "V3"), ("a", "b")):
        panel(
            ax,
            d[d.condition.eq(condition) & d.variant.eq(variant)],
            variant,
            scale,
            letter,
        )
    title = "Untreated" if condition == "untreated" else "80% virtual ALK inhibition"
    fig.suptitle(
        f"Signalling routes and reaction activity  |  {title}",
        x=0.04,
        ha="left",
        fontsize=15,
        weight="bold",
        color="#263B49",
    )
    fig.text(
        0.04,
        0.079,
        "42 accepted fits · median integrated |net rate| over 0–30 min · one linear width scale across both figures",
        fontsize=8.5,
        color="#51616D",
    )
    fig.text(
        0.04,
        0.045,
        "Selected signalling connections, not conserved material flow; omitted routes remain in the full model.\n"
        "R42/R44 and R32/R35/R37/R39 connect activators to products. * Net-rate sign reversal in at least one fit.\n"
        "Small links have a visibility floor; exact medians and IQRs are in the companion source table.",
        fontsize=7.5,
        color="#637581",
        va="top",
    )
    # Reference widths drawn in the same axes/data scale as the graph.
    for value, x in [(10, 8.7), (30, 9.9)]:
        ribbon(axes[1], x, -0.78, x + 0.6, -0.78, 0.34 * value / scale, "#708B9D")
        axes[1].text(
            x + 0.3, -1.01, str(value), ha="center", fontsize=7.5, color="#637581"
        )
    axes[1].text(9.2, -0.4, "Activity scale", fontsize=7.5, color="#637581")
    fig.subplots_adjust(left=0.025, right=0.995, top=0.925, bottom=0.12, hspace=0.06)
    return fig, axes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(SOURCE)
    d = original[
        original.reaction_id.isin(FOCUSED) & original.condition.isin(CONDITIONS)
    ].copy()
    expected_rows = len(FOCUSED) * len(CONDITIONS) * 2
    assert set(EDGES) == set(FOCUSED)
    assert (
        len(d) == expected_rows
        and not d.duplicated(["condition", "variant", "reaction_id"]).any()
    )
    for condition in CONDITIONS:
        for variant in ("V1", "V3"):
            assert set(
                d.loc[d.condition.eq(condition) & d.variant.eq(variant), "reaction_id"]
            ) == set(FOCUSED)
    assert (d.majority_integrated_net_direction == "positive").all(), (
        "Direction requires a different rendering"
    )
    scale = float(d[WIDTH].max())
    d.to_csv(OUT / "focused_sankey_source_values.csv", index=False)
    for condition in CONDITIONS:
        fig, axes = render_figure(d, condition, scale)
        for ext in ("png", "pdf", "svg"):
            save_figure(
                fig,
                OUT / f"focused_sankey_{condition}.{ext}",
                dpi=240,
                facecolor="white",
            )
        plt.close(fig)
    (OUT / "focused_sankey_validation.json").write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "unchanged_source_rows": expected_rows,
                "reaction_ids": list(FOCUSED),
                "added_erbb_pi3k_reactions": [3, 4, 5, 12, 13, 14],
                "width_metric": WIDTH,
                "common_maximum": scale,
                "linear_height_at_max": 0.34,
                "visibility_floor": 0.013,
                "all_majority_directions_positive": True,
                "formats": ["png", "pdf", "svg"],
                "source_values_preserved": True,
            },
            indent=2,
        )
        + "\n"
    )
    print("Rendered both contexts; common maximum", scale)


if __name__ == "__main__":
    main()

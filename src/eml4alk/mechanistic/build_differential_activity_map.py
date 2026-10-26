"""Compare variants on the focused network using saved, paired fit activities.

Width encodes the square root of the pooled median activity (84 observations).
Colour and labels encode the median of 42 within-fit V3/V1 ratios. These are
distinct summaries; neither represents a conserved flow or an output control.
"""

import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from .build_focused_sankey_publication import (
    CONDITIONS,
    EDGES,
    FOCUSED,
    NODES,
    node_label,
    node_width,
    ribbon,
)
from ..publication_style import VARIANT_DIFFERENCE_CMAP
from .figures import figure_path, save_figure
from .model_access import EXPECTED_FITS
from .paths import ANALYSIS, CONFIG, OUTPUTS

SOURCE = OUTPUTS / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz"
OUT = OUTPUTS / "differential_activity"
ACTIVITY = "integrated_absolute_net_activity"
CMAP = plt.get_cmap(VARIANT_DIFFERENCE_CMAP)
TITLES = {"untreated": "Untreated", "alk_inhibition_80": "80% virtual ALK inhibition"}
FIGURE_NAMES = {
    "untreated": "Figure3A_reaction_activity_untreated",
    "alk_inhibition_80": "Figure3B_reaction_activity_alk_inhibition_80",
}
MAX_WIDTH = 0.34


def summarize(source):
    data = source[
        source.condition.isin(CONDITIONS) & source.reaction_id.isin(FOCUSED)
    ].copy()
    keys = ["condition", "reaction_id", "fit_id"]
    if data.duplicated(keys + ["variant"]).any():
        raise ValueError("Duplicate fit/variant activities")
    pairs = data.pivot(index=keys, columns="variant", values=ACTIVITY)
    if set(pairs.columns) != {"V1", "V3"}:
        raise ValueError("Both variants are required")
    if not np.isfinite(pairs.to_numpy()).all() or (pairs <= 0).any().any():
        raise ValueError(
            "Ratios require strictly positive, finite paired activities; no pseudocount is used"
        )
    if len(pairs) != len(CONDITIONS) * len(FOCUSED) * EXPECTED_FITS:
        raise ValueError("Incomplete paired ensemble")
    pairs["ratio_V3_over_V1"] = pairs.V3 / pairs.V1
    pairs = pairs.reset_index()
    records = []
    fit_ids = set(pairs.fit_id)
    if len(fit_ids) != EXPECTED_FITS:
        raise ValueError("Unexpected fit count")
    for (condition, reaction), p in pairs.groupby(
        ["condition", "reaction_id"], sort=True
    ):
        if set(p.fit_id) != fit_ids or len(p) != EXPECTED_FITS:
            raise ValueError("Mismatched fits between reactions or conditions")
        ratios = p.ratio_V3_over_V1.to_numpy()
        q25, median, q75 = np.quantile(ratios, [0.25, 0.5, 0.75])
        records.append(
            dict(
                condition=condition,
                reaction_id=int(reaction),
                n_pairs=len(p),
                median_activity_V1=float(p.V1.median()),
                median_activity_V3=float(p.V3.median()),
                pooled_median_activity=float(np.median(p[["V1", "V3"]].to_numpy())),
                median_paired_ratio=median,
                q25_paired_ratio=q25,
                q75_paired_ratio=q75,
                log2_median_paired_ratio=float(np.log2(median)),
                n_V3_greater=int((ratios > 1).sum()),
                n_V3_lower=int((ratios < 1).sum()),
            )
        )
    summary = pd.DataFrame(records)
    for condition in CONDITIONS:
        if set(summary.loc[summary.condition.eq(condition), "reaction_id"]) != set(
            FOCUSED
        ):
            raise ValueError("Missing focused reactions")
    return pairs, summary


def draw_map(summary, condition, width_max, colour_limit):
    d = summary[summary.condition.eq(condition)].set_index("reaction_id")
    norm = Normalize(-colour_limit, colour_limit)
    # Preserve the network coordinate scale after removing the footer. Only
    # the lower ERBB inputs need extra space for their complete Shc routes.
    fig, ax = plt.subplots(figsize=(13.3, 7.65))
    ax.text(
        0.23,
        5.55,
        "ALK / ERBB → PI3K → AKT",
        fontsize=10,
        weight="bold",
        color="#263B49",
    )
    ax.text(
        0.23,
        1.72,
        "ALK / ERBB → shared GS → ERK",
        fontsize=10,
        weight="bold",
        color="#263B49",
    )
    for rid, (source, target, _) in EDGES.items():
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
        ax.patches[-1].set_alpha(1.0)
        tx, ty = (x0 + x1) / 2, (y0 + y1) / 2 + 0.46
        if rid in (8, 17):
            # Keep both converging ERBB links visible behind their labels.
            tx, ty = 4.60, y0 + 0.23
        if rid in (5, 14, 22):
            tx, ty = 4.12, {5: 4.40, 14: 3.73, 22: 2.36}[rid]
        ax.text(
            tx,
            ty,
            f"R{rid}\n{row.median_paired_ratio:.2f}×",
            ha="center",
            va="center",
            fontsize=8,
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
            x, y, label, ha="center", va="center", fontsize=8, color="#263B49", zorder=5
        )

    # A colour bar drawn in network coordinates preserves the explicit layout
    # through the shared manuscript-size exporter.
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
        fontsize=9,
    )
    for value in np.linspace(-colour_limit, colour_limit, 5):
        x = left + (value + colour_limit) / (2 * colour_limit) * (right - left)
        ax.plot([x, x], [bottom, bottom - 0.06], color="#637581", lw=0.6)
        ax.text(x, bottom - 0.18, f"{2**value:g}×", ha="center", va="top", fontsize=8)
    ax.text(left, 4.10, "Lower in V3", ha="left", fontsize=8, color=CMAP(0.0))
    ax.text(right, 4.10, "Higher in V3", ha="right", fontsize=8, color=CMAP(1.0))
    ax.text(
        8.3,
        5.18,
        "Neutral = equal activity; not a significance test",
        ha="center",
        fontsize=8,
        color="#637581",
    )
    ax.text(
        8.2,
        -0.05,
        "Width: square root of pooled median activity",
        ha="center",
        fontsize=8,
        color="#637581",
    )
    for value, x in [(1, 6.5), (10, 8), (30, 9.5)]:
        ribbon(
            ax,
            x,
            -0.49,
            x + 0.6,
            -0.49,
            MAX_WIDTH * np.sqrt(value / width_max),
            "#637581",
        )
        ax.text(x + 0.3, -0.85, str(value), ha="center", fontsize=8, color="#637581")
    ax.set(xlim=(-0.2, 11), ylim=(-1.83, 5.95))
    ax.axis("off")
    fig.suptitle(
        f"Variant differences along signalling routes  |  {TITLES[condition]}",
        x=0.04,
        ha="left",
        fontsize=14,
        weight="bold",
        color="#263B49",
    )
    fig.subplots_adjust(left=0.025, right=0.995, top=0.91, bottom=0.06)
    save_figure(fig, OUT / f"{FIGURE_NAMES[condition]}.png")
    plt.close(fig)


def main():
    if not {"png", "pdf", "svg"}.issubset(CONFIG["plotting"]["formats"]):
        raise ValueError(
            "Reaction-activity maps require plotting.formats to include png, pdf and svg"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, summary = summarize(pd.read_csv(SOURCE))
    width_max = float(summary.pooled_median_activity.max())
    colour_limit = max(
        2.0, float(np.ceil(summary.log2_median_paired_ratio.abs().max()))
    )
    pairs.to_csv(OUT / "paired_activities.csv", index=False)
    summary.to_csv(OUT / "activity_contrasts.csv", index=False)
    for condition in CONDITIONS:
        draw_map(summary, condition, width_max, colour_limit)
    # Bind the validation to the completed exports so curation cannot mix
    # stale images with newer activities after an interrupted redraw.
    figure_sha256 = {}
    for stem in FIGURE_NAMES.values():
        for extension in ("png", "pdf", "svg"):
            path = figure_path(OUT / f"{stem}.{extension}")
            figure_sha256[path.relative_to(ANALYSIS).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (OUT / "validation.json").write_text(
        json.dumps(
            dict(
                status="passed",
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                n_activity_observations=2 * len(pairs),
                n_pairs=len(pairs),
                n_reaction_contexts=len(summary),
                n_fits=EXPECTED_FITS,
                reaction_ids=list(FOCUSED),
                conditions=list(CONDITIONS),
                variants=["V1", "V3"],
                width_pooled_median_maximum=width_max,
                width_formula="0.34 * sqrt(pooled_median_activity / common_maximum)",
                width_floor=0,
                colour_log2_limits=[-colour_limit, colour_limit],
                colour_formula="log2(median_i(A_V3_i/A_V1_i))",
                pseudocount=0,
                ode_solves=0,
                refitting=False,
                positive_complete_pairs=True,
                uncertainty="paired per-fit activities and interquartile range in source tables; not confidence intervals",
                colour_map=VARIANT_DIFFERENCE_CMAP,
                figure_stems=FIGURE_NAMES,
                figure_sha256=figure_sha256,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        f"Rendered differential activity maps: {len(summary)} contrasts, {len(pairs)} pairs"
    )


if __name__ == "__main__":
    main()

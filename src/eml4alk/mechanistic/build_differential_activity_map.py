"""Compare variants on the focused network using saved, paired fit activities.

Width encodes the square root of the pooled median activity (84 observations).
Colour and labels encode the median of 42 within-fit V3/V1 ratios. These are
distinct summaries; neither represents a conserved flow or an output control.
"""

import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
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
from .figures import save_figure
from .model_access import EXPECTED_FITS
from .paths import OUTPUTS

SOURCE = OUTPUTS / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz"
OUT = OUTPUTS / "differential_activity"
ACTIVITY = "integrated_absolute_net_activity"
CMAP = LinearSegmentedColormap.from_list(
    "variant_activity", ["#B35806", "#B6B6B6", "#2166AC"]
)
TITLES = {"untreated": "Untreated", "alk_inhibition_80": "80% virtual ALK inhibition"}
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
    fig, ax = plt.subplots(figsize=(13.3, 8.8))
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
            tx, ty = x0 + 0.27, y0 + 0.23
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
    ax.text(0.25, -0.5, "ERBB inputs", fontsize=9, color="#637581")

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
    ax.text(left, 4.10, "Lower in V3", ha="left", fontsize=8, color="#B35806")
    ax.text(right, 4.10, "Higher in V3", ha="right", fontsize=8, color="#2166AC")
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
    ax.set(xlim=(-0.2, 11), ylim=(-1.12, 5.95))
    ax.axis("off")
    fig.suptitle(
        f"Variant differences along signalling routes  |  {TITLES[condition]}",
        x=0.04,
        ha="left",
        fontsize=14,
        weight="bold",
        color="#263B49",
    )
    fig.text(
        0.04,
        0.13,
        "42 paired fits · activity = integral of |net rate| over 0–30 min · common width and colour scales across conditions",
        fontsize=8,
        color="#51616D",
    )
    fig.text(
        0.04,
        0.07,
        "Colour uses a log-base-2 scale for the median paired ratio; labels show the ratio. Width uses the square root of pooled median activity.\n"
        "Activity is in model concentration units; width is transformed, with no minimum-width floor.\n"
        "Selected signalling influence, not conserved flow or output control. Arrows show the nominal forward route, not every fit's net direction.\n"
        "Ensemble variability is shown in the paired-distribution plot and source table.",
        fontsize=7.5,
        color="#637581",
        va="top",
    )
    fig.subplots_adjust(left=0.025, right=0.995, top=0.91, bottom=0.24)
    save_figure(fig, OUT / f"differential_activity_{condition}.png")
    plt.close(fig)


def draw_distributions(pairs, summary, colour_limit):
    order = [3, 4, 5, 12, 13, 14, 20, 21, 22, 42, 44, 23, 24, 25, 8, 17, 32, 35, 37, 39]
    norm = Normalize(-colour_limit, colour_limit)
    fig, axes = plt.subplots(1, 2, figsize=(12, 12), sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        s = summary[summary.condition.eq(condition)].set_index("reaction_id")
        for j, rid in enumerate(order):
            values = pairs.loc[
                pairs.condition.eq(condition) & pairs.reaction_id.eq(rid),
                "ratio_V3_over_V1",
            ].to_numpy()
            row = s.loc[rid]
            colour = CMAP(norm(row.log2_median_paired_ratio))
            ax.scatter(
                values,
                j + np.linspace(-0.13, 0.13, len(values)),
                color=colour,
                s=12,
                alpha=0.4,
                linewidths=0,
            )
            ax.plot(
                [row.q25_paired_ratio, row.q75_paired_ratio], [j, j], lw=2, color=colour
            )
            ax.scatter(
                row.median_paired_ratio,
                j,
                s=28,
                color=colour,
                edgecolor="white",
                zorder=4,
            )
        ax.axvline(1, ls="--", color="#637581", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(
            [1 / 32, 1 / 8, 0.5, 1, 2, 8, 32],
            ["1/32", "1/8", "0.5", "1", "2", "8", "32"],
        )
        ax.set_xlim(0.02, 40)
        ax.minorticks_off()
        ax.set_yticks(range(len(order)), [f"R{r}" for r in order])
        ax.tick_params(labelleft=True)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_title(TITLES[condition])
        ax.set_xlabel("Paired V3 / V1 activity (log scale)")
        ax.grid(axis="x", color="#E0E5E8", lw=0.6)
    fig.suptitle(
        "Variant differences across the calibrated ensemble", fontsize=14, weight="bold"
    )
    fig.text(
        0.04,
        0.025,
        "One dot per paired fit (n = 42); large dot = median; bar = interquartile range (not a confidence interval).\n"
        "Activity = integrated |net rate| over 0–30 min. Colour uses the same median paired-ratio scale as the network maps.",
        fontsize=8,
        color="#637581",
    )
    save_figure(fig, OUT / "differential_activity_paired_distributions.png")
    plt.close(fig)


def main():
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
    draw_distributions(pairs, summary, colour_limit)
    (OUT / "validation.json").write_text(
        json.dumps(
            dict(
                status="passed",
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                n_pairs=len(pairs),
                n_reaction_contexts=len(summary),
                n_fits=EXPECTED_FITS,
                reaction_ids=list(FOCUSED),
                width_pooled_median_maximum=width_max,
                width_formula="0.34 * sqrt(pooled_median_activity / common_maximum)",
                width_floor=0,
                colour_log2_limits=[-colour_limit, colour_limit],
                colour_formula="log2(median_i(A_V3_i/A_V1_i))",
                pseudocount=0,
                ode_solves=0,
                refitting=False,
                positive_complete_pairs=True,
                uncertainty="paired per-fit distribution and interquartile range; not confidence intervals",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        f"Rendered differential maps and paired distributions: {len(summary)} contrasts, {len(pairs)} pairs"
    )


if __name__ == "__main__":
    main()

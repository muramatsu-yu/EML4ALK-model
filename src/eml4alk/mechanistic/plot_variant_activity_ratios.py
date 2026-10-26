#!/usr/bin/env python3
"""Explain untreated variant contrasts using paired saved fit-level values."""

from .paths import REPOSITORY, OUTPUTS
from .figures import save_figure
import hashlib
import json
from datetime import datetime, timezone
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..publication_style import configure_publication_style as configure_arial

configure_arial()
import numpy as np
import pandas as pd

ROOT = REPOSITORY
SOURCE = OUTPUTS
OUT = SOURCE / "variant_activity_explanation"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [
        SOURCE / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz",
        SOURCE / "baseline_ensemble/viability_by_fit.csv",
    ]
    a = pd.read_csv(paths[0])
    a = a[a.condition.eq("untreated")]
    b = pd.read_csv(paths[1])
    b = b[b.condition.eq("untreated") & b.normalization.eq("untreated")]
    rows = []
    for rid in (20, 21, 22, 42, 44, 39):
        p = a[a.reaction_id.eq(rid)].pivot(
            index="fit_id", columns="variant", values="integrated_absolute_net_activity"
        )
        for fit, v in (p.V3 / p.V1).items():
            rows.append(
                dict(fit_id=fit, kind="Activity", label=f"R{rid}", ratio_V3_over_V1=v)
            )
    for obs in ("pAKT", "pERK"):
        p = b.pivot(index="fit_id", columns="variant", values=f"mean_{obs}")
        for fit, v in (p.V3 / p.V1).items():
            rows.append(dict(fit_id=fit, kind="Signal", label=obs, ratio_V3_over_V1=v))
    d = pd.DataFrame(rows)
    assert d.groupby(["kind", "label"]).size().eq(42).all()
    assert np.isfinite(d.ratio_V3_over_V1).all() and (d.ratio_V3_over_V1 > 0).all()
    d.to_csv(OUT / "paired_ratios_by_fit.csv", index=False)
    summary = (
        d.groupby(["kind", "label"], sort=False)
        .ratio_V3_over_V1.agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            n_V3_greater=lambda x: int((x > 1).sum()),
            n_V3_lower=lambda x: int((x < 1).sum()),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "paired_ratios_summary.csv", index=False)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 5.7), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    names = {
        "R20": "R20  ALK–PI3K recruitment",
        "R21": "R21  PI3K activation in complex",
        "R22": "R22  Active PI3K release",
        "R42": "R42  PIP3 production",
        "R44": "R44  AKT phosphorylation",
        "R39": "R39  ERK phosphorylation",
    }
    for ax, kind in zip(axes, ("Activity", "Signal")):
        s = d[d.kind.eq(kind)]
        labels = s.label.drop_duplicates().tolist()
        for j, label in enumerate(labels):
            v = s.loc[s.label.eq(label), "ratio_V3_over_V1"].to_numpy()
            q25, median, q75 = np.quantile(v, [0.25, 0.5, 0.75])
            color = "#299D8F" if label not in ("R39", "pERK") else "#D99142"
            ax.scatter(
                v,
                j + np.linspace(-0.11, 0.11, len(v)),
                color=color,
                alpha=0.28,
                s=16,
                lw=0,
            )
            ax.plot([q25, q75], [j, j], color=color, lw=3)
            ax.scatter(median, j, color=color, edgecolor="white", s=45, zorder=4)
            ax.text(
                1.02,
                j,
                f"{median:.2f}×",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=10,
                weight="bold",
                color=color,
            )
        ax.axvline(1, color="#586D7B", ls="--", lw=1)
        ax.set_xscale("log", base=2)
        ticks = (
            [0.25, 0.5, 1, 2, 4, 8, 16, 32] if kind == "Activity" else [0.5, 1, 2, 4, 8]
        )
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_yticks(range(len(labels)), [names.get(l, l) for l in labels], fontsize=9)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel("V3 / V1 within the same fit (log scale)")
        ax.set_title(
            "Integrated reaction activity"
            if kind == "Activity"
            else "Time-mean signalling output",
            loc="left",
            fontsize=12,
            weight="bold",
        )
        ax.grid(axis="x", color="#E0E5E8", lw=0.6)
    fig.suptitle(
        "Untreated variants: quantify the differences hidden by ribbon widths",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.035,
        "One point per accepted fit (n=42) · bars: IQR · large dots and numbers: median paired ratios\n"
        "Above 1: higher in V3; below 1: lower in V3. Activity = integral of |net rate|; signals = 0–30 min means.\n"
        "Ratios are calculated within each fit before summarizing; they are not ratios of ensemble medians.",
        fontsize=9,
        color="#586D7B",
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.92), w_pad=4)
    for ext in ("png", "pdf", "svg"):
        save_figure(
            fig,
            OUT / f"paired_variant_activity_and_signals.{ext}",
            dpi=230,
            bbox_inches="tight",
        )
    plt.close(fig)
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "new_ode_solves": 0,
                "inputs_sha256": {
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in paths
                },
                "checks": [
                    "42 paired fits per contrast",
                    "all ratios finite and positive",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

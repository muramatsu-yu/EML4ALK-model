#!/usr/bin/env python3
"""Balance and complete-factorial analyses of the authorized mechanism swaps."""

from .paths import OUTPUTS
from .figures import save_figure
import itertools
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..publication_style import configure_publication_style as configure_arial

configure_arial()
import numpy as np
import pandas as pd

from .run_mechanism_swaps import (
    OUT,
    CHECKPOINTS,
    TIMES,
    BACKGROUND,
    OBSERVABLES,
    FLUX_REACTIONS,
    BLOCKS,
    fingerprint,
    load_accepted_fits,
)

COLORS = {"V1": "#377eb8", "V3": "#e41a1c"}
BLOCK_COLORS = {1: "#4D91B3", 2: "#9270AB", 4: "#D99142"}
MASK_ORDER = [0, 1, 2, 4, 3, 5, 6, 7]
MASK_NAMES = {
    0: "V3",
    1: "R",
    2: "C",
    4: "E",
    3: "R+C",
    5: "R+E",
    6: "C+E",
    7: "All = V1",
}
CONDITION_LABELS = {
    "untreated": "Untreated",
    "alk_inhibition_80": "80% virtual ALK inhibition",
}


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        save_figure(
            fig, OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def describe(values):
    a = np.asarray(values, float)
    assert np.isfinite(a).all()
    q = np.quantile(a, [0.25, 0.5, 0.75])
    return dict(
        median=q[1], q25=q[0], q75=q[2], mean=a.mean(), minimum=a.min(), maximum=a.max()
    )


def dot_interval(ax, values, x, color, vertical=True, jitter=0.14):
    values = np.asarray(values)
    q25, med, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    loc = x + np.linspace(-jitter, jitter, len(values))
    if vertical:
        ax.scatter(loc, values, s=11, color=color, alpha=0.23, lw=0)
        ax.plot([x, x], [q25, q75], lw=3, color=color)
        ax.scatter(x, med, s=38, color=color, edgecolor="white", lw=0.7, zorder=4)
    else:
        ax.scatter(values, loc, s=11, color=color, alpha=0.23, lw=0)
        ax.plot([q25, q75], [x, x], lw=3, color=color)
        ax.scatter(med, x, s=38, color=color, edgecolor="white", lw=0.7, zorder=4)


def baseline_balance(signals, integrals):
    base = signals[signals.swap_mask.isin([0, 7])].copy()
    base["variant"] = base.swap_mask.map({0: "V3", 7: "V1"})
    f = integrals.pivot(
        index=["fit_id", "condition", "swap_mask"],
        columns="reaction_id",
        values="integrated_net_rate",
    )
    rows = []
    routes = []
    saved_compare = []
    old = pd.read_csv(OUTPUTS / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz")
    old = old[old.condition.isin(BACKGROUND)].set_index(
        ["fit_id", "variant", "condition", "reaction_id"]
    )
    for row in base.itertuples():
        rates = f.loc[(row.fit_id, row.condition, row.swap_mask)]
        for species, production, removal in [
            ("PIP3", rates[42], rates[43]),
            ("pAKT", rates[44], rates[45]),
            ("pERK", rates[39], rates[40]),
            ("aPI3K", rates[5] + rates[14] + rates[22], rates[30]),
        ]:
            assert production > 0 and removal >= 0
            rows.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    variant=row.variant,
                    species=species,
                    integrated_production=production,
                    integrated_removal=removal,
                    net_accumulation=production - removal,
                    fraction_production_removed=removal / production,
                    final_signal=getattr(row, f"final_{species}"),
                )
            )
        total = rates[5] + rates[14] + rates[22]
        for rid, label in [(5, "EGFR"), (14, "ERBB2/3"), (22, "ALK")]:
            assert rates[rid] >= 0
            routes.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    variant=row.variant,
                    reaction_id=rid,
                    route=label,
                    integrated_active_PI3K_production=rates[rid],
                    fraction=rates[rid] / total,
                )
            )
        for rid in FLUX_REACTIONS:
            before = old.loc[
                (row.fit_id, row.variant, row.condition, rid), "integrated_net_flux"
            ]
            saved_compare.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    variant=row.variant,
                    reaction_id=rid,
                    old_sampled_integral=before,
                    new_auxiliary_integral=rates[rid],
                    difference=rates[rid] - before,
                )
            )
    balance = pd.DataFrame(rows)
    route = pd.DataFrame(routes)
    balance.to_csv(OUT / "baseline_activation_deactivation_balance.csv", index=False)
    route.to_csv(OUT / "baseline_active_PI3K_input_routes.csv", index=False)
    pd.DataFrame(saved_compare).to_csv(
        OUT / "saved_flux_quadrature_comparison.csv", index=False
    )
    groups = []
    for key, d in balance.groupby(["condition", "variant", "species"]):
        row = dict(zip(["condition", "variant", "species"], key))
        for col in [
            "integrated_production",
            "integrated_removal",
            "net_accumulation",
            "fraction_production_removed",
        ]:
            row.update({f"{col}_{k}": v for k, v in describe(d[col]).items()})
        groups.append(row)
    pd.DataFrame(groups).to_csv(OUT / "baseline_balance_summary.csv", index=False)
    summary = []
    for key, d in route.groupby(["condition", "variant", "route"]):
        summary.append(
            dict(
                zip(["condition", "variant", "route"], key),
                **describe(d.fraction * 100),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "PI3K_input_fraction_summary.csv", index=False)
    # These fractions partition actual production of one pool, unlike sums of
    # arbitrary activity along a signalling pathway.
    sums = route.groupby(["fit_id", "condition", "variant"]).fraction.sum()
    np.testing.assert_allclose(sums, 1, atol=1e-12)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for i, condition in enumerate(BACKGROUND):
        for j, species in enumerate(("PIP3", "pAKT", "pERK")):
            ax = axes[i, j]
            d = balance[balance.condition.eq(condition) & balance.species.eq(species)]
            for x, variant in enumerate(("V1", "V3")):
                for offset, col, color, label in [
                    (-0.23, "integrated_production", "#299D8F", "Production"),
                    (0, "integrated_removal", "#82939F", "Removal"),
                    (0.23, "net_accumulation", "#D99142", "Net accumulation"),
                ]:
                    values = d[d.variant.eq(variant)][col]
                    assert (values > 0).all()
                    dot_interval(ax, values, x + offset, color, jitter=0.06)
                    if i == j == x == 0:
                        ax.scatter([], [], color=color, label=label)
            ax.set_yscale("log")
            ax.set_xticks([0, 1], ["V1", "V3"])
            ax.set_title(
                f"{species} | {CONDITION_LABELS[condition]}",
                loc="left",
                fontsize=10,
                weight="bold",
            )
            ax.grid(axis="y", color="#E3E8EB", lw=0.5)
            if j == 0:
                ax.set_ylabel("Integrated amount")
    fig.suptitle(
        "Activation is opposed by deactivation",
        x=0.02,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.02,
        0.015,
        "42 fits per variant/background · faint points: fits · bars: IQR · large dots: medians\n"
        "Effective model units; signed rates integrated as ODE states. Net accumulation = final − initial pool size; initial active pools are zero.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    save(fig, "activation_deactivation_balance")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.5), sharey=True)
    for ax, condition in zip(axes, BACKGROUND):
        for j, label in enumerate(("EGFR", "ERBB2/3", "ALK")):
            for variant, offset in [("V1", -0.15), ("V3", 0.15)]:
                values = (
                    route.loc[
                        route.condition.eq(condition)
                        & route.route.eq(label)
                        & route.variant.eq(variant),
                        "fraction",
                    ]
                    * 100
                )
                dot_interval(ax, values, j + offset, COLORS[variant], jitter=0.045)
                if j == 0:
                    ax.scatter([], [], color=COLORS[variant], label=variant)
        ax.set_xticks([0, 1, 2], ["EGFR\nR5", "ERBB2/3\nR14", "ALK\nR22"])
        ax.set_ylim(-2, 102)
        ax.set_title(
            CONDITION_LABELS[condition], loc="left", weight="bold", fontsize=11
        )
        ax.grid(axis="y", color="#E3E8EB", lw=0.5)
    axes[0].set_ylabel("Share of integrated active-PI3K production (%)")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Active PI3K receives input from three receptor routes",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Each fit's fractions sum to 100%; separately displayed medians need not. All three inputs produce the same aPI3K pool.\n"
        "R30-mediated deactivation is accounted for separately. This partition is not a downstream AKT-control coefficient.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    save(fig, "PI3K_input_routes")
    return balance, route


def trajectories():
    curves = {}
    late = []
    for fit in load_accepted_fits(None):
        for condition in BACKGROUND:
            with np.load(
                CHECKPOINTS / f"{fit.fit_id}_{condition}.npz", allow_pickle=False
            ) as d:
                for mask, variant in [(7, "V1"), (0, "V3")]:
                    curves.setdefault((condition, variant), []).append(
                        d["trajectories"][mask]
                    )
                    for j, obs in enumerate(OBSERVABLES[:4]):
                        y = d["trajectories"][mask, j]
                        late.append(
                            dict(
                                fit_id=fit.fit_id,
                                condition=condition,
                                variant=variant,
                                observable=obs,
                                mean_first_5min=float(y[:301].mean()),
                                mean_last_5min=float(y[1500:].mean()),
                                relative_change_last_5min=float(
                                    (y[-1] - y[1500]) / y[-1]
                                ),
                                final_value=float(y[-1]),
                                peak_value=float(y.max()),
                                peak_time_seconds=float(TIMES[y.argmax()]),
                            )
                        )
    pd.DataFrame(late).to_csv(OUT / "baseline_temporal_diagnostics.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.7))
    summary = []
    for i, condition in enumerate(BACKGROUND):
        for j, obs in enumerate(("PIP3", "pAKT", "pERK")):
            ax = axes[i, j]
            for variant in ("V1", "V3"):
                y = np.stack(curves[(condition, variant)])[:, OBSERVABLES.index(obs), :]
                q25, med, q75 = np.quantile(y, [0.25, 0.5, 0.75], axis=0)
                ax.plot(TIMES / 60, med, color=COLORS[variant], lw=1.8, label=variant)
                ax.fill_between(
                    TIMES / 60, q25, q75, color=COLORS[variant], alpha=0.13, lw=0
                )
                for t, a, b, c in zip(TIMES, q25, med, q75):
                    summary.append(
                        dict(
                            condition=condition,
                            variant=variant,
                            observable=obs,
                            time_seconds=t,
                            q25=a,
                            median=b,
                            q75=c,
                        )
                    )
            ax.set_title(
                f"{obs} | {CONDITION_LABELS[condition]}",
                loc="left",
                weight="bold",
                fontsize=10,
            )
            ax.set_xlabel("Time (min)")
            ax.set_ylabel("Signal (effective model units)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        "The balance produces different signal trajectories",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Lines: ensemble medians · shading: IQR across 42 fits. Marginal summaries do not represent one individual trajectory.\n"
        "These 30-min model trajectories are not matched to the paper's longer experimental measurement times.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    save(fig, "baseline_signal_timecourses")
    pd.DataFrame(summary).to_csv(
        OUT / "baseline_trajectory_summary.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def factorial(signals, controls):
    metrics = []
    for row in signals.itertuples():
        for obs in ("aPI3K", "PIP3", "pAKT", "pERK"):
            value = getattr(row, f"mean_{obs}")
            assert value > 0
            metrics.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    swap_mask=row.swap_mask,
                    metric=f"signal_{obs}",
                    value=np.log2(value),
                    units="log2 signal",
                )
            )
    for row in controls.itertuples():
        for obs in ("pAKT", "pERK"):
            metrics.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    swap_mask=row.swap_mask,
                    metric=f"control_R{row.reaction_id}_{obs}",
                    value=getattr(row, f"control_{obs}"),
                    units="finite log-control coefficient",
                )
            )
    metrics = pd.DataFrame(metrics)
    contrasts = []
    shapley = []
    interactions = []
    for key, d in metrics.groupby(
        ["fit_id", "condition", "metric", "units"], sort=False
    ):
        base = dict(zip(["fit_id", "condition", "metric", "units"], key))
        v = d.set_index("swap_mask").value
        assert set(v.index) == set(range(8))
        for mask in range(8):
            contrasts.append(
                dict(
                    base,
                    swap_mask=mask,
                    contrast_to_V1=v[mask] - v[7],
                    change_from_V3=v[mask] - v[0],
                )
            )
        phis = []
        for bit in (1, 2, 4):
            phi = 0.0
            for mask in range(8):
                if mask & bit:
                    continue
                k = mask.bit_count()
                weight = math.factorial(k) * math.factorial(2 - k) / math.factorial(3)
                phi += weight * (v[mask] - v[mask | bit])
            phis.append(phi)
            shapley.append(
                dict(
                    base,
                    block_bit=bit,
                    block=BLOCKS[bit],
                    contribution_to_V3_minus_V1=phi,
                    total_V3_minus_V1=v[0] - v[7],
                )
            )
        np.testing.assert_allclose(sum(phis), v[0] - v[7], atol=1e-12, rtol=1e-12)
        for a, b in itertools.combinations((1, 2, 4), 2):
            other = 7 ^ a ^ b
            for mask in (0, other):
                interactions.append(
                    dict(
                        base,
                        block_a=a,
                        block_b=b,
                        other_block_mask=mask,
                        interaction=v[mask]
                        - v[mask | a]
                        - v[mask | b]
                        + v[mask | a | b],
                    )
                )
    contrasts = pd.DataFrame(contrasts)
    shapley = pd.DataFrame(shapley)
    interactions = pd.DataFrame(interactions)
    contrasts.to_csv(OUT / "counterfactual_contrasts_by_fit.csv", index=False)
    shapley.to_csv(OUT / "mechanism_attributions_by_fit.csv", index=False)
    interactions.to_csv(OUT / "mechanism_interactions_by_fit.csv", index=False)
    summary = []
    for key, d in contrasts.groupby(["condition", "metric", "swap_mask"], sort=False):
        summary.append(
            dict(
                zip(["condition", "metric", "swap_mask"], key),
                **describe(d.contrast_to_V1),
            )
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "counterfactual_contrast_summary.csv", index=False)
    attribution = []
    for key, d in shapley.groupby(
        ["condition", "metric", "block_bit", "block"], sort=False
    ):
        attribution.append(
            dict(
                zip(["condition", "metric", "block_bit", "block"], key),
                **describe(d.contribution_to_V3_minus_V1),
                mean_absolute=float(d.contribution_to_V3_minus_V1.abs().mean()),
            )
        )
    attribution = pd.DataFrame(attribution)
    attribution.to_csv(OUT / "mechanism_attribution_summary.csv", index=False)
    # Closure and reversal only where the original contrast is not near zero.
    closure = []
    for key, d in contrasts.groupby(["condition", "metric"], sort=False):
        p = d.pivot(index="fit_id", columns="swap_mask", values="contrast_to_V1")
        tol = np.log2(1.01) if key[1].startswith("signal") else 0.01
        eligible = p[0].abs() > tol
        for mask in range(1, 8):
            before = p.loc[eligible, 0]
            after = p.loc[eligible, mask]
            closure.append(
                dict(
                    condition=key[0],
                    metric=key[1],
                    swap_mask=mask,
                    n_eligible=int(eligible.sum()),
                    n_gap_reduced=int((after.abs() < before.abs()).sum()),
                    n_gap_closed_to_margin=int((after.abs() <= tol).sum()),
                    n_robust_reversal=int(
                        ((before * after < 0) & (after.abs() > tol)).sum()
                    ),
                    median_remaining_signed_gap_fraction=float(
                        (after / before).median()
                    )
                    if len(before)
                    else np.nan,
                )
            )
    pd.DataFrame(closure).to_csv(OUT / "gap_closure_and_reversal.csv", index=False)
    return contrasts, shapley, attribution


def swap_figures(contrasts, shapley):
    for kind, cols, filename in [
        ("signal", ["signal_pAKT", "signal_pERK"], "mechanism_swaps_signals"),
        (
            "control",
            ["control_R20_pAKT", "control_R23_pERK"],
            "mechanism_swaps_control",
        ),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for i, condition in enumerate(BACKGROUND):
            for j, metric in enumerate(cols):
                ax = axes[i, j]
                for x, mask in enumerate(MASK_ORDER):
                    a = contrasts.loc[
                        contrasts.condition.eq(condition)
                        & contrasts.metric.eq(metric)
                        & contrasts.swap_mask.eq(mask),
                        "contrast_to_V1",
                    ]
                    color = (
                        "#C94B57"
                        if mask == 0
                        else ("#2878A4" if mask == 7 else "#688793")
                    )
                    dot_interval(ax, a, x, color)
                ax.axhline(0, color="#607581", ls="--", lw=0.8)
                ax.set_xticks(
                    range(8),
                    [MASK_NAMES[m] for m in MASK_ORDER],
                    rotation=35,
                    ha="right",
                )
                ax.set_title(
                    f"{metric.replace('signal_', '').replace('control_', '').replace('_', ' → ')} | {CONDITION_LABELS[condition]}",
                    loc="left",
                    fontsize=10,
                    weight="bold",
                )
                ax.set_ylabel(
                    "log$_2$(hybrid signal / V1 signal)"
                    if kind == "signal"
                    else "Hybrid control − V1 control"
                )
        fig.suptitle(
            "Which V3 mechanisms generate the signal difference?"
            if kind == "signal"
            else "Which mechanisms generate the control difference?",
            x=0.02,
            ha="left",
            fontsize=14,
            weight="bold",
        )
        fig.text(
            0.02,
            0.015,
            "Each label identifies blocks replaced with V1 values: R = ALK recruitment; C = condensate regulation; E = extra ERBB2/3 pool.\n"
            "All other values remain paired and fixed; no refitting. All three replacements recover V1. Dots: fits; bars: IQR; large dots: medians.\n"
            "These are hypothetical within-model interventions, not drug treatments or experimentally constructed variants.",
            fontsize=8,
            color="#52606B",
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.94))
        save(fig, filename)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    for i, condition in enumerate(BACKGROUND):
        for j, obs in enumerate(("pAKT", "pERK")):
            ax = axes[i, j]
            for x, bit in enumerate((1, 2, 4)):
                a = shapley.loc[
                    shapley.condition.eq(condition)
                    & shapley.metric.eq(f"signal_{obs}")
                    & shapley.block_bit.eq(bit),
                    "contribution_to_V3_minus_V1",
                ]
                dot_interval(ax, a, x, BLOCK_COLORS[bit])
            ax.axhline(0, color="#607581", lw=0.8)
            ax.set_xticks(
                [0, 1, 2], ["Recruitment", "Condensate", "ERBB pool"], fontsize=9
            )
            ax.set_title(
                f"{obs} | {CONDITION_LABELS[condition]}",
                loc="left",
                fontsize=10,
                weight="bold",
            )
            ax.set_ylabel("Contribution to log$_2$(V3/V1)")
    fig.suptitle(
        "Mechanism contributions averaged across all replacement orders",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Exact three-block Shapley decomposition: contributions sum to the V3–V1 log-signal difference within every fit.\n"
        "Positive contributions favour V3; negative contributions favour V1. The allocation averages interactions across six orders.\n"
        "Bars show IQR, not uncertainty intervals for patients. Separate marginal medians need not sum to the median total.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    save(fig, "mechanism_contributions")


def baseline_audit(signals, controls):
    old = pd.read_csv(
        OUTPUTS / "strong_reaction_inhibition/tight_baseline_by_fit.csv.gz"
    )
    b = signals[signals.swap_mask.isin([0, 7])].copy()
    b["variant"] = b.swap_mask.map({0: "V3", 7: "V1"})
    b = b.merge(old, on=["fit_id", "condition", "variant"], validate="one_to_one")
    rows = []
    for row in b.itertuples():
        for obs in ("pAKT", "pERK", "PIP3"):
            new = getattr(row, f"mean_{obs}")
            prev = getattr(row, f"tight_mean_{obs}")
            rows.append(
                dict(
                    fit_id=row.fit_id,
                    condition=row.condition,
                    variant=row.variant,
                    observable=obs,
                    new_mean=new,
                    saved_tight_mean=prev,
                    relative_difference=(new - prev) / prev,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "saved_tight_baseline_comparison.csv", index=False)
    assert result.relative_difference.abs().max() < 0.001
    # Reaction-rate and state changes allowed by each mask, audited explicitly.
    from .run_mechanism_swaps import load_model_equation

    _, C, V = load_model_equation()
    checks = []
    for fit in load_accepted_fits(None):
        for condition in BACKGROUND:
            with np.load(
                CHECKPOINTS / f"{fit.fit_id}_{condition}.npz", allow_pickle=False
            ) as d:
                for mask in range(8):
                    allowed = set()
                    if mask & 1:
                        allowed |= {C.k20_V3, C.k23_V3}
                    if mask & 2:
                        allowed |= {C.K_COND_V3, C.n_COND_V3}
                    changed = set(
                        np.flatnonzero(d["parameters"][mask] != d["parameters"][0])
                    )
                    ys = set(
                        np.flatnonzero(
                            d["initial_values"][mask] != d["initial_values"][0]
                        )
                    )
                    assert changed <= allowed and ys <= (
                        {V.ErbB2_3} if mask & 4 else set()
                    )
                    checks.append(
                        dict(
                            fit_id=fit.fit_id,
                            condition=condition,
                            swap_mask=mask,
                            n_changed_parameters=len(changed),
                            n_changed_initials=len(ys),
                            authorized_scope_only=True,
                        )
                    )
    pd.DataFrame(checks).to_csv(OUT / "swap_scope_audit.csv", index=False)
    return result


def main():
    manifest = json.loads((OUT / "run_manifest.json").read_text())
    assert manifest["fingerprint"] == fingerprint()[0]
    s = pd.read_csv(OUT / "counterfactual_signals.csv")
    c = pd.read_csv(OUT / "counterfactual_controls.csv")
    f = pd.read_csv(OUT / "counterfactual_flux_integrals.csv")
    balance, route = baseline_balance(s, f)
    trajectories()
    contrasts, shapley, attribution = factorial(s, c)
    swap_figures(contrasts, shapley)
    audit = baseline_audit(s, c)
    print(
        attribution[attribution.metric.isin(["signal_pAKT", "signal_pERK"])][
            ["condition", "metric", "block", "median", "mean", "mean_absolute"]
        ].to_string(index=False)
    )
    print(
        "Max relative difference against saved tighter baselines:",
        audit.relative_difference.abs().max(),
    )


if __name__ == "__main__":
    main()

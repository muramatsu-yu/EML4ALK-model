#!/usr/bin/env python3
"""Join saved reaction activity and finite-perturbation control by calibrated fit.

Post-processing only: no fitting, parameter changes, or ODE solves. The paired
variant hypotheses are exploratory, motivated by previously inspected medians;
they are not treated as independent experimental validation.
"""

from .paths import REPOSITORY, OUTPUTS, REFERENCE_FITS
from .figures import save_figure
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..publication_style import configure_publication_style as configure_arial

configure_arial()
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = REPOSITORY
OUT = OUTPUTS / "mechanistic_consistency"
SOURCE = OUTPUTS
KEYS = ["fit_id", "variant", "condition", "reaction_id"]
CONDITIONS = ("untreated", "alk_inhibition_80")
TITLES = {"untreated": "Untreated", "alk_inhibition_80": "80% virtual ALK inhibition"}
COLORS = {"V1": "#377eb8", "V3": "#e41a1c"}
SELECTED = (3, 6, 12, 15, 20, 23, 32, 37, 39, 42, 44)
LABELS = {
    3: "R3  EGFR → PI3K recruitment",
    6: "R6  EGFR → Shc recruitment",
    12: "R12  ERBB2/3 → PI3K recruitment",
    15: "R15  ERBB2/3 → Shc recruitment",
    20: "R20  ALK → PI3K recruitment",
    23: "R23  ALK → Shc recruitment",
    32: "R32  Shared GS → Ras activation",
    37: "R37  MEK activation",
    39: "R39  ERK activation",
    42: "R42  PIP3 production",
    44: "R44  AKT activation",
}
INPUTS = {}


def read(relative):
    path = SOURCE / relative
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def save(fig, stem):
    for ext in ("png", "pdf", "svg"):
        save_figure(
            fig, OUT / f"{stem}.{ext}", dpi=220, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def stats(a):
    a = np.asarray(a, float)
    assert np.isfinite(a).all()
    q = np.quantile(a, [0.25, 0.5, 0.75])
    return {
        "q25": q[0],
        "median": q[1],
        "q75": q[2],
        "minimum": a.min(),
        "maximum": a.max(),
    }


def sign(a, tol):
    return np.where(a > tol, 1, np.where(a < -tol, -1, 0))


def validate_grid(frame, fits, reactions, conditions=CONDITIONS):
    assert not frame.duplicated(KEYS).any()
    expected = pd.MultiIndex.from_product(
        [fits, ["V1", "V3"], conditions, reactions], names=KEYS
    )
    actual = pd.MultiIndex.from_frame(frame[KEYS])
    assert len(expected.difference(actual)) == len(actual.difference(expected)) == 0


def paired_values(frame, value, condition, reaction=None):
    d = frame[frame.condition.eq(condition)]
    if reaction is not None:
        d = d[d.reaction_id.eq(reaction)]
    assert not d.duplicated(["fit_id", "variant"]).any()
    return d.pivot(index="fit_id", columns="variant", values=value).sort_index()


def compare_plot(joined, condition):
    fig, axes = plt.subplots(
        1, 3, figsize=(12.6, 7.0), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]}
    )
    d = joined[joined.condition.eq(condition)]
    columns = ["integrated_absolute_net_activity", "control_pAKT", "control_pERK"]
    for ax, column, title in zip(
        axes, columns, ["Reaction activity", "Control of pAKT", "Control of pERK"]
    ):
        for j, rid in enumerate(SELECTED):
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, color="#F4F6F8", zorder=0)
            for variant, offset in [("V1", -0.13), ("V3", 0.13)]:
                values = d.loc[
                    d.reaction_id.eq(rid) & d.variant.eq(variant), column
                ].to_numpy()
                q25, med, q75 = np.quantile(values, [0.25, 0.5, 0.75])
                y = j + offset
                ax.scatter(
                    values,
                    y + np.linspace(-0.055, 0.055, len(values)),
                    s=8,
                    color=COLORS[variant],
                    alpha=0.18,
                    linewidths=0,
                )
                ax.plot([q25, q75], [y, y], color=COLORS[variant], lw=2.6)
                ax.scatter(
                    [med],
                    [y],
                    s=30,
                    color=COLORS[variant],
                    edgecolor="white",
                    lw=0.6,
                    zorder=4,
                )
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_yticks(range(len(SELECTED)), [LABELS[r] for r in SELECTED])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DBE1E5", lw=0.5)
        if column.startswith("control"):
            ax.axvline(0, color="#78848C", lw=0.8)
            ax.set_xlabel("Finite log-control coefficient C")
        else:
            ax.set_xscale("log")
            ax.set_xlabel("Integrated |net rate| (model units · s)")
    axes[0].invert_yaxis()
    fig.suptitle(
        f"Activity and output control  |  {TITLES[condition]}",
        x=0.02,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    for variant in COLORS:
        axes[0].scatter([], [], color=COLORS[variant], label=variant)
    axes[0].legend(loc="lower right", frameon=False)
    fig.text(
        0.02,
        0.02,
        "42 accepted fits · faint points: individual fits · thick lines: IQR · dots: medians\n"
        "C = log(Y at 90% reaction rate / baseline Y) / log(0.9). Positive C: reducing the reaction lowers the signal.\n"
        "Matched standard-solver results throughout; tighter-solver checks for seven reactions are reported separately.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.95), w_pad=2)
    save(fig, f"activity_and_control_{condition}")


def activity_control_summary(joined):
    rows = []
    ranks = []
    for key, d in joined.groupby(["variant", "condition", "reaction_id"], sort=True):
        row = dict(zip(["variant", "condition", "reaction_id"], key))
        row["n_fits"] = len(d)
        for col in ["integrated_absolute_net_activity", "control_pAKT", "control_pERK"]:
            row.update({f"{col}_{k}": v for k, v in stats(d[col]).items()})
        for obs in ("pAKT", "pERK"):
            values = d[f"control_{obs}"]
            row[f"{obs}_n_positive_gt_0p01"] = int((values > 0.01).sum())
            row[f"{obs}_n_negative_lt_minus0p01"] = int((values < -0.01).sum())
            row[f"{obs}_n_within_0p01"] = int((values.abs() <= 0.01).sum())
            # A descriptive association across optimization runs, not a causal test.
            rho = spearmanr(d.integrated_absolute_net_activity, values).statistic
            row[f"{obs}_activity_control_spearman"] = rho
        rows.append(row)
    for key, d in joined.groupby(["fit_id", "variant", "condition"]):
        for obs in ("pAKT", "pERK"):
            row = dict(zip(["fit_id", "variant", "condition"], key))
            row.update(
                observable=obs,
                spearman_activity_vs_absolute_control=float(
                    spearmanr(
                        d.integrated_absolute_net_activity, d[f"control_{obs}"].abs()
                    ).statistic
                ),
            )
            ranks.append(row)
    pd.DataFrame(ranks).to_csv(
        OUT / "within_fit_activity_control_rank_association.csv", index=False
    )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "activity_control_summary.csv", index=False)
    return result


def variant_patterns(joined, baseline, tight):
    rows = []
    for condition in CONDITIONS:
        tests = []
        for rid, direction in [(20, 1), (23, -1)]:
            p = paired_values(
                joined, "integrated_absolute_net_activity", condition, rid
            )
            tests.append(
                (
                    f"R{rid}_activity",
                    f"R{rid} activity: V3 {'>' if direction > 0 else '<'} V1",
                    np.log2(p.V3 / p.V1),
                    direction,
                    "log2(V3/V1)",
                    None,
                )
            )
        for obs, direction in [("pAKT", 1), ("pERK", -1)]:
            p = paired_values(baseline, f"mean_{obs}", condition)
            tests.append(
                (
                    f"{obs}_signal",
                    f"{obs} signal: V3 {'>' if direction > 0 else '<'} V1",
                    np.log2(p.V3 / p.V1),
                    direction,
                    "log2(V3/V1)",
                    None,
                )
            )
        for rid, obs, direction in [(20, "pAKT", 1), (23, "pERK", -1)]:
            p = paired_values(joined, f"control_{obs}", condition, rid)
            q = paired_values(tight, f"local_log_response_{obs}", condition, rid)
            tests.append(
                (
                    f"R{rid}_{obs}_control",
                    f"R{rid} → {obs} control: V3 {'>' if direction > 0 else '<'} V1",
                    p.V3 - p.V1,
                    direction,
                    "C(V3)-C(V1)",
                    q.V3 - q.V1,
                )
            )
        for key, label, values, direction, units, tightvalues in tests:
            for fit, value in values.items():
                tol = np.log2(1.01) if units.startswith("log2") else 0.01
                rows.append(
                    dict(
                        fit_id=fit,
                        condition=condition,
                        hypothesis=key,
                        label=label,
                        contrast=value,
                        contrast_units=units,
                        expected_direction=direction,
                        direction_support=bool(direction * value > 0),
                        practical_tolerance=tol,
                        status=int(sign(direction * value, tol)),
                        tighter_contrast=np.nan
                        if tightvalues is None
                        else tightvalues.loc[fit],
                        evidence_status="exploratory_prior_median_pattern_not_paper_validation",
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "variant_patterns_by_fit.csv", index=False)
    summaries = []
    for (condition, key, label), d in result.groupby(
        ["condition", "hypothesis", "label"], sort=False
    ):
        summaries.append(
            dict(
                condition=condition,
                hypothesis=key,
                label=label,
                n_fits=len(d),
                n_direction_support=int(d.direction_support.sum()),
                n_support_beyond_tolerance=int(d.status.eq(1).sum()),
                n_opposite_beyond_tolerance=int(d.status.eq(-1).sum()),
                n_near_zero=int(d.status.eq(0).sum()),
                **stats(d.contrast),
            )
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "variant_patterns_summary.csv", index=False)
    return result, summary


def pattern_plot(patterns, fits, manifest):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), sharey=True)
    joint_rows = []
    for ax, condition in zip(axes, CONDITIONS):
        d = patterns[patterns.condition.eq(condition)]
        order = d.hypothesis.drop_duplicates().tolist()
        labels = d.drop_duplicates("hypothesis").set_index("hypothesis").label
        matrix = d.pivot(index="hypothesis", columns="fit_id", values="status").loc[
            order, fits
        ]
        ax.imshow(
            matrix,
            cmap=ListedColormap(["#CF6A76", "#E9EDF0", "#238C8D"]),
            vmin=-1,
            vmax=1,
            aspect="auto",
        )
        ax.set_yticks(range(len(order)), [labels[k] for k in order], fontsize=9)
        for j, key in enumerate(order):
            ax.text(
                len(fits) + 0.3,
                j,
                f"{int((matrix.loc[key] == 1).sum())}/{len(fits)}",
                va="center",
                fontsize=9,
            )
        ax.set_xlim(-0.5, len(fits) + 5)
        ticks = np.arange(0, len(fits), 5)
        ax.set_xticks(
            ticks, [fits[i].replace("fit_seed", "") for i in ticks], fontsize=8
        )
        ax.set_xlabel("Calibration seed (same order in both panels)")
        ax.set_title(TITLES[condition], loc="left", weight="bold", pad=13)
        joint = matrix.eq(1).all(axis=0)
        raw = (
            d.pivot(index="hypothesis", columns="fit_id", values="direction_support")
            .loc[order, fits]
            .all(axis=0)
        )
        ax.set_title(
            f"{TITLES[condition]}\nAll six: {joint.sum()}/{len(fits)}; direction only: {raw.sum()}/{len(fits)}",
            loc="left",
            weight="bold",
            fontsize=10,
            pad=13,
        )
        for fit in fits:
            joint_rows.append(
                dict(
                    condition=condition,
                    fit_id=fit,
                    all_six_beyond_tolerance=bool(joint[fit]),
                    all_six_direction_only=bool(raw[fit]),
                )
            )
    axes[1].tick_params(labelleft=False)
    fig.suptitle(
        "Does one parameter set reproduce the whole median-based interpretation?",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Teal: expected direction beyond margin · grey: near zero · rose: opposite direction beyond margin\n"
        "Margins: 1% for activity/signal ratios; 0.01 for control differences. These are descriptive choices, not significance tests.\n"
        "Exploratory hypotheses from previously seen model medians; not independent experimental validation.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.94), w_pad=2)
    save(fig, "paired_variant_consistency")
    joint = pd.DataFrame(joint_rows).merge(
        manifest[["fit_id", "final_rmse"]], on="fit_id", validate="many_to_one"
    )
    joint.to_csv(OUT / "joint_variant_patterns_by_fit.csv", index=False)
    return joint


def rmse_plot(patterns, joint):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        counts = (
            patterns[patterns.condition.eq(condition)]
            .groupby("fit_id")
            .status.apply(lambda a: int((a == 1).sum()))
        )
        d = (
            joint[joint.condition.eq(condition)]
            .set_index("fit_id")
            .join(counts.rename("n_supported"))
        )
        ax.scatter(
            d.final_rmse,
            d.n_supported,
            s=28,
            c=np.where(d.all_six_beyond_tolerance, "#238C8D", "#A8B2BA"),
            alpha=0.85,
        )
        ax.set_title(TITLES[condition], loc="left", weight="bold")
        ax.set_xlabel("Calibration RMSE (accepted ≤14)")
        ax.set_yticks(range(7))
        ax.set_ylim(-0.3, 6.5)
        rho = spearmanr(d.final_rmse, d.n_supported).statistic
        ax.text(
            0.03,
            0.04,
            f"Descriptive Spearman ρ = {rho:.2f}",
            transform=ax.transAxes,
            fontsize=9,
        )
    axes[0].set_ylabel("Exploratory patterns supported (of six)")
    fig.suptitle(
        "Fit error and internal-pattern consistency",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Restricted to accepted fits; not a test of convergence or a comparison with continued optimization.\n"
        "Pattern counts are exploratory and do not constitute an experimental validation score.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    save(fig, "fit_error_and_pattern_consistency")


def paired_activity_control_plot(patterns):
    """Each point is a real fit, not a pair of independently pooled medians."""
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.5), sharex="col")
    allrows = []
    for i, condition in enumerate(CONDITIONS):
        for j, (rid, obs, direction) in enumerate([(20, "pAKT", 1), (23, "pERK", -1)]):
            d = patterns[patterns.condition.eq(condition)]
            a = d[d.hypothesis.eq(f"R{rid}_activity")].set_index("fit_id")
            c = (
                d[d.hypothesis.eq(f"R{rid}_{obs}_control")]
                .set_index("fit_id")
                .loc[a.index]
            )
            x = a.contrast
            y = c.contrast
            both = a.status.eq(1) & c.status.eq(1)
            ax = axes[i, j]
            ax.axvline(0, color="#83929D", lw=0.8)
            ax.axhline(0, color="#83929D", lw=0.8)
            ax.axhspan(-0.01, 0.01, color="#EDF0F3", zorder=0)
            ax.scatter(
                x,
                y,
                c=np.where(both, "#238C8D", "#C86D78"),
                s=33,
                alpha=0.8,
                edgecolor="white",
                lw=0.4,
            )
            ax.set_title(
                f"R{rid} → {obs}  |  {TITLES[condition]}",
                loc="left",
                fontsize=10,
                weight="bold",
            )
            ax.set_ylabel("Control difference: C(V3) − C(V1)")
            ax.set_xlabel(f"R{rid} activity: log$_2$(V3/V1)")
            rho = spearmanr(x, y).statistic
            ax.text(
                0.04,
                0.96,
                f"Both expected contrasts: {both.sum()}/42\nDescriptive Spearman ρ = {rho:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
            )
            for fit in x.index:
                allrows.append(
                    dict(
                        condition=condition,
                        reaction_id=rid,
                        observable=obs,
                        fit_id=fit,
                        log2_activity_V3_over_V1=x.loc[fit],
                        control_V3_minus_V1=y.loc[fit],
                        both_expected_beyond_margin=bool(both.loc[fit]),
                        tighter_control_V3_minus_V1=c.loc[fit, "tighter_contrast"],
                    )
                )
    fig.suptitle(
        "Does higher reaction activity imply greater output control?",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "One point per calibrated fit. Expected contrasts: R20 higher in V3; R23 lower in V3, for both activity and control.\n"
        "Teal: both contrasts supported beyond margins; rose: at least one is not. Grey band: |control difference| ≤0.01.\n"
        "Exploratory within-model analysis; 10% reaction-rate probes are not drug treatments.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.105, 1, 0.95), h_pad=2.5)
    save(fig, "variant_activity_vs_control")
    d = pd.DataFrame(allrows)
    d.to_csv(OUT / "variant_activity_control_concordance.csv", index=False)
    return d


def context_control_plot(joined):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.8), sharey=True, sharex=True)
    tests = [
        (3, "pAKT"),
        (12, "pAKT"),
        (20, "pAKT"),
        (6, "pERK"),
        (15, "pERK"),
        (23, "pERK"),
    ]
    rows = []
    for ax, variant in zip(axes, ("V1", "V3")):
        for j, (rid, obs) in enumerate(tests):
            d = joined[joined.variant.eq(variant) & joined.reaction_id.eq(rid)]
            p = d.pivot(index="fit_id", columns="condition", values=f"control_{obs}")
            delta = p.alk_inhibition_80 - p.untreated
            q25, med, q75 = np.quantile(delta, [0.25, 0.5, 0.75])
            ax.scatter(
                delta,
                j + np.linspace(-0.12, 0.12, len(delta)),
                s=14,
                alpha=0.4,
                color=COLORS[variant],
                lw=0,
            )
            ax.plot([q25, q75], [j, j], color=COLORS[variant], lw=3)
            ax.scatter(med, j, s=35, edgecolor="white", color=COLORS[variant], zorder=3)
            for fit, value in delta.items():
                rows.append(
                    dict(
                        fit_id=fit,
                        variant=variant,
                        reaction_id=rid,
                        observable=obs,
                        control_change_ALK80_minus_untreated=value,
                    )
                )
        ax.axvline(0, color="#83929D", lw=0.8)
        ax.set_yticks(
            range(len(tests)), [f"{LABELS[r]} → {o}" for r, o in tests], fontsize=8
        )
        ax.set_title(variant, loc="left", weight="bold", color=COLORS[variant])
        ax.set_xlabel("Control change after virtual ALK inhibition")
        ax.grid(axis="x", color="#DBE1E5", lw=0.5)
    axes[0].invert_yaxis()
    fig.suptitle(
        "How does ALK inhibition redistribute reaction control?",
        x=0.02,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.02,
        0.02,
        "Paired changes within each of 42 fits · dots: individual fits · thick lines: IQR · large dots: medians\n"
        "Positive: greater local influence in the 80% virtual ALK-inhibition background. No claim of matched lorlatinib dose.\n"
        "Reaction-specific probes do not reproduce whole-receptor inhibition; this is a mechanistic explanation to test.",
        fontsize=8,
        color="#52606B",
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.94), w_pad=2)
    save(fig, "control_redistribution")
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "control_redistribution_by_fit.csv", index=False)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    activity = read("reaction_flux/integrated_reaction_flux_by_fit.csv.gz")
    control = read("reaction_control/reaction_control_by_fit.csv.gz")
    baseline = read("baseline_ensemble/viability_by_fit.csv")
    tight = read("strong_reaction_inhibition/tight_local_vs_step4a_by_fit.csv.gz")
    strong = read(
        "strong_reaction_inhibition/selected_reaction_responses_by_fit.csv.gz"
    )
    manifest_path = REFERENCE_FITS / "manifest.csv"
    INPUTS[str(manifest_path.relative_to(ROOT.parent))] = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest.accepted.eq(True)].copy()
    manifest["fit_id"] = manifest.seed.map(lambda v: f"fit_seed{int(v):03d}")
    fits = sorted(manifest.fit_id)
    assert len(fits) == 42
    reactions = sorted(control.reaction_id.unique())
    assert len(reactions) == 41
    validate_grid(control, fits, reactions)
    activity = activity[
        activity.condition.isin(CONDITIONS) & activity.reaction_id.isin(reactions)
    ]
    validate_grid(activity, fits, reactions)
    assert np.allclose(control.reaction_scale_factor, 0.9)
    for obs in ("pAKT", "pERK"):
        expected = np.log(
            control[f"perturbed_mean_{obs}"] / control[f"baseline_mean_{obs}"]
        ) / np.log(0.9)
        np.testing.assert_allclose(
            expected, control[f"log_control_coefficient_{obs}"], atol=1e-10, rtol=1e-10
        )
    joined = control.merge(
        activity[KEYS + ["integrated_absolute_net_activity"]],
        on=KEYS,
        validate="one_to_one",
    )
    joined = joined.rename(
        columns={
            f"log_control_coefficient_{o}": f"control_{o}" for o in ("pAKT", "pERK")
        }
    )
    joined.to_csv(
        OUT / "activity_control_by_fit.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    baseline = baseline[baseline.normalization.eq("untreated")].copy()
    assert (
        len(baseline) == 42 * 2 * 6
        and not baseline.duplicated(["fit_id", "variant", "condition"]).any()
    )
    summary = activity_control_summary(joined)
    for condition in CONDITIONS:
        compare_plot(joined, condition)
    patterns, ps = variant_patterns(joined, baseline, tight)
    joint = pattern_plot(patterns, fits, manifest)
    paired_activity_control_plot(patterns)
    context_control_plot(joined)
    rmse_plot(patterns, joint)
    # Numerical sensitivity is kept separate, never silently substituted for
    # the uniform 41-reaction dataset used in the figures.
    numerical = []
    for key, d in tight.groupby(["variant", "condition", "reaction_id"]):
        for obs in ("pAKT", "pERK"):
            a = d[f"local_log_response_{obs}"]
            b = d[f"step4a_log_response_{obs}"]
            numerical.append(
                dict(
                    zip(["variant", "condition", "reaction_id"], key),
                    observable=obs,
                    max_abs_control_difference=float((a - b).abs().max()),
                    n_practical_direction_disagreements=int(
                        (sign(a, 0.01) != sign(b, 0.01)).sum()
                    ),
                )
            )
    pd.DataFrame(numerical).to_csv(OUT / "numerical_control_audit.csv", index=False)
    # Finite 10% vs 80% perturbations at the same tight tolerances.
    strong_checks = []
    for key, d in strong.groupby(["variant", "condition", "reaction_id"]):
        for obs in ("pAKT", "pERK"):
            p = d.pivot(
                index="fit_id",
                columns="reaction_scale_factor",
                values=f"finite_log_response_{obs}",
            )
            assert set(p.columns) == {0.2, 0.9} and len(p) == 42
            strong_checks.append(
                dict(
                    zip(["variant", "condition", "reaction_id"], key),
                    observable=obs,
                    n_same_direction_beyond_0p01=int(
                        (
                            (sign(p[0.2], 0.01) == sign(p[0.9], 0.01))
                            & (sign(p[0.9], 0.01) != 0)
                        ).sum()
                    ),
                    median_local_C=float(p[0.9].median()),
                    median_strong_C=float(p[0.2].median()),
                    median_strong_signal_change_percent=float(
                        ((0.2 ** p[0.2] - 1) * 100).median()
                    ),
                )
            )
    pd.DataFrame(strong_checks).to_csv(
        OUT / "local_and_strong_control_consistency.csv", index=False
    )
    # Margin audit prevents a single arbitrary cut-off from defining the finding.
    sensitivity = []
    for margin in (0, 0.005, 0.01, 0.02):
        d = patterns.copy()
        tol = np.where(
            d.contrast_units.str.startswith("log2"), np.log2(1 + margin), margin
        )
        d["support"] = d.contrast * d.expected_direction > tol
        for cond, g in d.groupby("condition"):
            sensitivity.append(
                dict(
                    condition=cond,
                    ratio_margin=margin,
                    control_margin=margin,
                    n_all_six=int(g.groupby("fit_id").support.all().sum()),
                    n_fits=42,
                )
            )
    pd.DataFrame(sensitivity).to_csv(
        OUT / "joint_pattern_margin_audit.csv", index=False
    )
    # Cross-check the newly recomputed medians against the prior validated table.
    old = read("reaction_control/signalling_control_summary.csv")
    for obs in ("pAKT", "pERK"):
        check = summary.merge(
            old[old.observable.eq(obs)],
            on=["variant", "condition", "reaction_id"],
            validate="one_to_one",
        )
        np.testing.assert_allclose(
            check[f"control_{obs}_median"],
            check.log_control_coefficient_median,
            atol=1e-12,
            rtol=1e-12,
        )
    metadata = dict(
        source_kind="integrated_rerun",
        accepted_fits=42,
        active_reactions=41,
        matched_activity_control_rows=len(joined),
        new_ode_solves=0,
        inputs_sha256=INPUTS,
        checks=[
            "complete 42 × 2 × 2 × 41 join",
            "finite control formula independently recomputed",
            "summary medians reproduce prior validated outputs",
            "within-fit variant pairing",
            "tighter-tolerance and strong-perturbation audits retained separately",
        ],
        interpretation="Exploratory ensemble consistency; accepted optimization runs are not posterior draws.",
    )
    (OUT / "validation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(ps.to_string(index=False))
    print(
        "Joint:",
        joint.groupby("condition")[
            ["all_six_beyond_tolerance", "all_six_direction_only"]
        ]
        .sum()
        .to_dict(),
    )
    print("Validated", len(joined), "matched rows; output", OUT)


if __name__ == "__main__":
    main()

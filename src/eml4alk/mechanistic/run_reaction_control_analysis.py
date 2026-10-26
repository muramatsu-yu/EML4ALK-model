#!/usr/bin/env python3
"""Step 4A: reaction-level control of signalling and viability.

For every active source reaction, this driver multiplies that reaction's net
rate inside the unchanged ODE right-hand side by 0.9. It evaluates all 42
accepted fits for V1 and V3 in untreated and 80% ALK-inhibition backgrounds.

Positive signalling outputs use a finite logarithmic control coefficient.
The existing viability readout is unbounded and can be negative, so it is
reported as a signed percentage-point change with exact AKT/ERK contributions,
not as a logarithmic coefficient. This is an idealized reaction-specific
probe, not a drug model, parameter sensitivity, or variance decomposition.
"""

from __future__ import annotations

from .paths import DYNAMICS_TOLERANCE
from .figures import save_figure
import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ..publication_style import configure_publication_style as configure_arial

configure_arial()
from matplotlib.lines import Line2D  # noqa: E402

from .run_baseline_ensemble import (  # noqa: E402
    CONDITIONS,
    EXPECTED_FITS,
    NEGATIVE_STATE_TOLERANCE,
    OBSERVABLES,
    OBSERVABLE_LABELS,
    TIME_SECONDS,
    VARIANTS,
    AcceptedFit,
    apply_context,
    extract_observables,
    load_accepted_fits,
    load_model_equation,
    safe_linear_viability,
)
from .run_reaction_flux_analysis import (  # noqa: E402
    BOOKKEEPING_REACTIONS,
    direction_consistency,
    load_reaction_catalog,
)
from .model_access import N_ACTIVE_REACTIONS
from .paths import (  # noqa: E402
    BASELINE_ENSEMBLE_OUTPUT,
    REACTION_CONTROL_OUTPUT,
    REACTION_FLUX_OUTPUT,
    ensure_output_directories,
)


CONTROL_CONDITION_NAMES = ("untreated", "alk_inhibition_80")
CONTROL_CONDITIONS = tuple(
    condition for condition in CONDITIONS if condition.name in CONTROL_CONDITION_NAMES
)
REACTION_SCALE = 0.9
REACTION_INHIBITION_PERCENT = 100.0 * (1.0 - REACTION_SCALE)
SIGNAL_POSITIVE_TOLERANCE = 1e-12
CONTROL_ZERO_TOLERANCE = 1e-8
VIABILITY_ZERO_TOLERANCE = 1e-8
CONTEXT_LABELS = {
    ("untreated", "V1"): "V1\nUntreated",
    ("untreated", "V3"): "V3\nUntreated",
    ("alk_inhibition_80", "V1"): "V1\nALK inh. 80%",
    ("alk_inhibition_80", "V3"): "V3\nALK inh. 80%",
}
VARIANT_COLORS = {"V1": "#377eb8", "V3": "#e41a1c"}
CONDITION_MARKERS = {"untreated": "o", "alk_inhibition_80": "s"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-fits",
        type=int,
        default=None,
        help=(
            "Development-only fit limit. Omit for the 42-fit scientific run. "
            "Limited runs write to a separate smoke-test directory."
        ),
    )
    return parser.parse_args()


def active_reaction_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    active = catalog[~catalog["reaction_id"].isin(BOOKKEEPING_REACTIONS)].copy()
    if len(active) != N_ACTIVE_REACTIONS:
        raise ValueError(f"Expected 41 active reactions, found {len(active)}.")
    if active["reaction_id"].duplicated().any():
        raise ValueError("Active reaction identifiers are not unique.")
    return active.reset_index(drop=True)


def load_baseline_reference(fits: list[AcceptedFit]) -> pd.DataFrame:
    """Load Step 2 time means and untreated-normalized viability terms."""

    trajectory_path = BASELINE_ENSEMBLE_OUTPUT / "fit_level_trajectories.csv.gz"
    viability_path = BASELINE_ENSEMBLE_OUTPUT / "viability_by_fit.csv"
    for path in (trajectory_path, viability_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Step 2 input: {path}")

    fit_ids = {fit.fit_id for fit in fits}
    trajectory = pd.read_csv(
        trajectory_path,
        usecols=["fit_id", "variant", "condition", *OBSERVABLES],
    )
    trajectory = trajectory[
        trajectory["fit_id"].isin(fit_ids)
        & trajectory["variant"].isin(VARIANTS)
        & trajectory["condition"].isin(CONTROL_CONDITION_NAMES)
    ]
    means = (
        trajectory.groupby(["fit_id", "variant", "condition"], sort=False)[
            list(OBSERVABLES)
        ]
        .mean()
        .reset_index()
        .rename(columns={name: f"baseline_mean_{name}" for name in OBSERVABLES})
    )

    viability = pd.read_csv(viability_path)
    viability = viability[
        viability["fit_id"].isin(fit_ids)
        & viability["variant"].isin(VARIANTS)
        & viability["condition"].isin(CONTROL_CONDITION_NAMES)
        & (viability["normalization"] == "untreated")
    ][
        [
            "fit_id",
            "variant",
            "condition",
            "reference_condition",
            "reference_mean_pAKT",
            "reference_mean_pERK",
            "b_pAKT",
            "c_pERK",
            "linear_score_numerator",
            "linear_score_denominator",
            "viability_percent",
            "mean_pAKT",
            "mean_pERK",
        ]
    ].copy()
    viability = viability.rename(
        columns={
            "linear_score_numerator": "baseline_linear_score_numerator",
            "linear_score_denominator": "viability_reference_denominator",
            "viability_percent": "baseline_viability_percent",
            "mean_pAKT": "step2_mean_pAKT",
            "mean_pERK": "step2_mean_pERK",
        }
    )

    expected = len(fits) * len(VARIANTS) * len(CONTROL_CONDITIONS)
    keys = ["fit_id", "variant", "condition"]
    for name, frame in (("trajectory means", means), ("viability", viability)):
        if len(frame) != expected or frame.duplicated(keys).any():
            raise ValueError(
                f"Expected {expected} unique Step 2 {name} rows, found {len(frame)}."
            )
    baseline = means.merge(viability, on=keys, how="inner", validate="one_to_one")
    if not np.allclose(
        baseline["baseline_mean_pAKT"],
        baseline["step2_mean_pAKT"],
        atol=1e-12,
        rtol=1e-12,
    ) or not np.allclose(
        baseline["baseline_mean_pERK"],
        baseline["step2_mean_pERK"],
        atol=1e-12,
        rtol=1e-12,
    ):
        raise ValueError("Step 2 trajectory and viability signal means disagree.")
    return baseline.drop(columns=["step2_mean_pAKT", "step2_mean_pERK"]).sort_values(
        keys, kind="stable"
    )


def solve_observable_means(
    fit: AcceptedFit,
    variant: str,
    condition: Any,
    equation: Any,
    C: Any,
    V: Any,
) -> tuple[np.ndarray, dict[str, object]]:
    parameters, initial_values = apply_context(
        fit.parameters, fit.initial_values, variant, condition, C, V
    )
    solution = solve_ivp(
        equation.diffeq,
        (float(TIME_SECONDS[0]), float(TIME_SECONDS[-1])),
        initial_values,
        args=tuple(parameters),
        method="BDF",
        t_eval=TIME_SECONDS,
        atol=DYNAMICS_TOLERANCE,
        rtol=DYNAMICS_TOLERANCE,
    )
    if not solution.success:
        raise RuntimeError(
            f"ODE solve failed for {fit.fit_id}, {variant}, {condition.name}: "
            f"{solution.message}"
        )
    if solution.y.shape != (V.NUM, len(TIME_SECONDS)):
        raise RuntimeError(f"Unexpected ODE state shape: {solution.y.shape}.")
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError(
            f"Non-finite ODE state for {fit.fit_id}, {variant}, {condition.name}."
        )
    observables = extract_observables(solution.y, V)
    if not np.all(np.isfinite(observables)):
        raise RuntimeError("Non-finite observable encountered.")
    minimum_state = float(np.min(solution.y))
    diagnostics = {
        "solver_success": True,
        "minimum_state": minimum_state,
        "state_below_minus_1e_6": minimum_state < NEGATIVE_STATE_TOLERANCE,
        "n_function_evaluations": int(solution.nfev),
        "n_jacobian_evaluations": int(solution.njev),
        "n_lu_decompositions": int(solution.nlu),
    }
    return observables.mean(axis=1), diagnostics


def run_scale_one_probe(
    fits: list[AcceptedFit],
    baseline: pd.DataFrame,
    equation_class: Any,
    C: Any,
    V: Any,
    probe_reaction_id: int,
) -> pd.DataFrame:
    """Confirm that a reaction multiplier of one reproduces saved Step 2 means."""

    fit = fits[0]
    baseline_index = baseline.set_index(["fit_id", "variant", "condition"])
    equation = equation_class(perturbation={probe_reaction_id: 1.0})
    rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        for condition in CONTROL_CONDITIONS:
            observed, _diagnostics = solve_observable_means(
                fit, variant, condition, equation, C, V
            )
            reference = baseline_index.loc[(fit.fit_id, variant, condition.name)]
            for observable, value in zip(OBSERVABLES, observed):
                expected = float(reference[f"baseline_mean_{observable}"])
                rows.append(
                    {
                        "fit_id": fit.fit_id,
                        "variant": variant,
                        "condition": condition.name,
                        "reaction_id_with_scale_one": probe_reaction_id,
                        "observable": observable,
                        "saved_step2_mean": expected,
                        "scale_one_probe_mean": float(value),
                        "absolute_difference": abs(float(value) - expected),
                    }
                )
    result = pd.DataFrame(rows)
    if not np.allclose(
        result["scale_one_probe_mean"],
        result["saved_step2_mean"],
        atol=1e-8,
        rtol=1e-8,
    ):
        raise RuntimeError("Scale-one reaction probe did not reproduce Step 2.")
    return result


def finite_log_control(baseline: float, perturbed: float) -> float:
    if baseline <= SIGNAL_POSITIVE_TOLERANCE or perturbed <= SIGNAL_POSITIVE_TOLERANCE:
        return np.nan
    return float(np.log(perturbed / baseline) / np.log(REACTION_SCALE))


def relative_change_percent(baseline: float, perturbed: float) -> float:
    if abs(baseline) <= SIGNAL_POSITIVE_TOLERANCE:
        return np.nan
    return float(100.0 * (perturbed - baseline) / baseline)


def simulate_control_ensemble(
    fits: list[AcceptedFit],
    active_catalog: pd.DataFrame,
    baseline: pd.DataFrame,
    equation_class: Any,
    C: Any,
    V: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reaction_ids = tuple(active_catalog["reaction_id"].astype(int))
    metadata = active_catalog.set_index("reaction_id")
    baseline_index = baseline.set_index(["fit_id", "variant", "condition"])
    equations = {
        reaction_id: equation_class(perturbation={reaction_id: REACTION_SCALE})
        for reaction_id in reaction_ids
    }
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    total = len(fits) * len(VARIANTS) * len(CONTROL_CONDITIONS) * len(reaction_ids)
    completed = 0

    for fit in fits:
        for variant in VARIANTS:
            for condition in CONTROL_CONDITIONS:
                reference = baseline_index.loc[(fit.fit_id, variant, condition.name)]
                for reaction_id in reaction_ids:
                    perturbed_means, solve_diagnostics = solve_observable_means(
                        fit,
                        variant,
                        condition,
                        equations[reaction_id],
                        C,
                        V,
                    )
                    row: dict[str, object] = {
                        "fit_id": fit.fit_id,
                        "variant": variant,
                        "condition": condition.name,
                        "with_hrg": condition.with_hrg,
                        "alk_activity": condition.alk_activity,
                        "reaction_id": reaction_id,
                        "organizational_group": metadata.loc[
                            reaction_id, "organizational_group"
                        ],
                        "nominal_ode_equation": metadata.loc[
                            reaction_id, "nominal_ode_equation"
                        ],
                        "reaction_scale_factor": REACTION_SCALE,
                        "reaction_inhibition_percent": REACTION_INHIBITION_PERCENT,
                    }
                    for observable, perturbed in zip(OBSERVABLES, perturbed_means):
                        base = float(reference[f"baseline_mean_{observable}"])
                        perturbed = float(perturbed)
                        row[f"baseline_mean_{observable}"] = base
                        row[f"perturbed_mean_{observable}"] = perturbed
                        row[f"delta_mean_{observable}"] = perturbed - base
                        row[f"relative_change_{observable}_percent"] = (
                            relative_change_percent(base, perturbed)
                        )
                        row[f"log_control_coefficient_{observable}"] = (
                            finite_log_control(base, perturbed)
                        )

                    perturbed_viability, perturbed_numerator, denominator = (
                        safe_linear_viability(
                            float(row["perturbed_mean_pAKT"]),
                            float(row["perturbed_mean_pERK"]),
                            float(reference["reference_mean_pAKT"]),
                            float(reference["reference_mean_pERK"]),
                            fit.b_pakt,
                            fit.c_perk,
                        )
                    )
                    if not np.isclose(
                        denominator,
                        float(reference["viability_reference_denominator"]),
                        atol=1e-12,
                        rtol=1e-12,
                    ):
                        raise RuntimeError("Viability reference denominator changed.")
                    if not np.isclose(
                        fit.b_pakt,
                        float(reference["b_pAKT"]),
                        atol=1e-12,
                        rtol=1e-12,
                    ) or not np.isclose(
                        fit.c_perk,
                        float(reference["c_pERK"]),
                        atol=1e-12,
                        rtol=1e-12,
                    ):
                        raise RuntimeError(
                            "Fit viability coefficients do not match Step 2."
                        )
                    baseline_viability = float(reference["baseline_viability_percent"])
                    delta_viability = perturbed_viability - baseline_viability
                    akt_contribution = (
                        100.0 * fit.b_pakt * float(row["delta_mean_pAKT"]) / denominator
                    )
                    erk_contribution = (
                        100.0 * fit.c_perk * float(row["delta_mean_pERK"]) / denominator
                    )
                    row.update(
                        {
                            "b_pAKT": fit.b_pakt,
                            "c_pERK": fit.c_perk,
                            "reference_condition": reference["reference_condition"],
                            "reference_mean_pAKT": float(
                                reference["reference_mean_pAKT"]
                            ),
                            "reference_mean_pERK": float(
                                reference["reference_mean_pERK"]
                            ),
                            "viability_reference_denominator": denominator,
                            "baseline_linear_score_numerator": float(
                                reference["baseline_linear_score_numerator"]
                            ),
                            "perturbed_linear_score_numerator": perturbed_numerator,
                            "baseline_viability_percent": baseline_viability,
                            "perturbed_viability_percent": perturbed_viability,
                            "delta_viability_percentage_points": delta_viability,
                            "delta_viability_AKT_contribution_percentage_points": akt_contribution,
                            "delta_viability_ERK_contribution_percentage_points": erk_contribution,
                            "viability_decomposition_residual": delta_viability
                            - akt_contribution
                            - erk_contribution,
                        }
                    )
                    rows.append(row)
                    diagnostics.append(
                        {
                            "fit_id": fit.fit_id,
                            "variant": variant,
                            "condition": condition.name,
                            "reaction_id": reaction_id,
                            "reaction_scale_factor": REACTION_SCALE,
                            **solve_diagnostics,
                        }
                    )
                    completed += 1
                    if completed % 100 == 0 or completed == total:
                        print(
                            f"Completed {completed}/{total} reaction-control solves.",
                            flush=True,
                        )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def robust_stats(values: np.ndarray) -> dict[str, float | int]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {
            "n_finite": 0,
            "mean": np.nan,
            "std_ddof0": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "median_absolute": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
        }
    return {
        "n_finite": len(finite),
        "mean": float(finite.mean()),
        "std_ddof0": float(finite.std(ddof=0)),
        "median": float(np.median(finite)),
        "q25": float(np.quantile(finite, 0.25)),
        "q75": float(np.quantile(finite, 0.75)),
        "median_absolute": float(np.median(np.abs(finite))),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
    }


def add_prefixed_stats(row: dict[str, object], prefix: str, values: np.ndarray) -> None:
    for name, value in robust_stats(values).items():
        row[f"{prefix}_{name}"] = value


def add_direction_stats(
    row: dict[str, object], prefix: str, values: np.ndarray, tolerance: float
) -> None:
    consistency = direction_consistency(values, tolerance=tolerance)
    for name in (
        "n_negative",
        "n_positive",
        "n_zero",
        "fraction_negative",
        "fraction_positive",
        "fraction_zero",
        "majority_direction",
        "majority_direction_fraction",
        "majority_direction_count",
        "direction_tied",
        "direction_unanimous",
    ):
        row[f"{prefix}_{name}"] = consistency[name]


def summarize_signalling_control(fit_level: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "variant",
        "condition",
        "with_hrg",
        "alk_activity",
        "reaction_id",
        "organizational_group",
        "nominal_ode_equation",
    ]
    rows: list[dict[str, object]] = []
    for keys, group in fit_level.groupby(group_columns, sort=False):
        metadata = dict(zip(group_columns, keys))
        for observable in OBSERVABLES:
            row = {**metadata, "observable": observable, "n_fits": len(group)}
            control = group[f"log_control_coefficient_{observable}"].to_numpy(float)
            relative = group[f"relative_change_{observable}_percent"].to_numpy(float)
            delta = group[f"delta_mean_{observable}"].to_numpy(float)
            add_prefixed_stats(row, "log_control_coefficient", control)
            add_prefixed_stats(row, "relative_change_percent", relative)
            add_prefixed_stats(row, "delta_mean_signal", delta)
            add_direction_stats(
                row, "log_control_coefficient", control, CONTROL_ZERO_TOLERANCE
            )
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_median_absolute_control_within_context_output"] = summary.groupby(
        ["variant", "condition", "observable"], sort=False
    )["log_control_coefficient_median_absolute"].rank(method="min", ascending=False)
    return summary.sort_values(
        ["observable", "condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def summarize_viability_control(fit_level: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "variant",
        "condition",
        "with_hrg",
        "alk_activity",
        "reaction_id",
        "organizational_group",
        "nominal_ode_equation",
    ]
    metrics = {
        "delta_viability": "delta_viability_percentage_points",
        "AKT_contribution": "delta_viability_AKT_contribution_percentage_points",
        "ERK_contribution": "delta_viability_ERK_contribution_percentage_points",
    }
    rows: list[dict[str, object]] = []
    for keys, group in fit_level.groupby(group_columns, sort=False):
        row = dict(zip(group_columns, keys))
        row["n_fits"] = len(group)
        for prefix, column in metrics.items():
            values = group[column].to_numpy(float)
            add_prefixed_stats(row, prefix, values)
            add_direction_stats(row, prefix, values, VIABILITY_ZERO_TOLERANCE)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_median_absolute_viability_effect_within_context"] = summary.groupby(
        ["variant", "condition"], sort=False
    )["delta_viability_median_absolute"].rank(method="min", ascending=False)
    return summary.sort_values(
        ["condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def build_paired_tables(
    fit_level: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["fit_id", "condition", "reaction_id"]
    metadata = fit_level[
        keys + ["organizational_group", "nominal_ode_equation"]
    ].drop_duplicates(keys)
    v1 = fit_level[fit_level["variant"] == "V1"].set_index(keys)
    v3 = fit_level[fit_level["variant"] == "V3"].set_index(keys)
    if not v1.index.equals(v3.index):
        v3 = v3.reindex(v1.index)
    if v3.isna().all(axis=1).any():
        raise RuntimeError("Could not align V1 and V3 reaction-control rows.")
    paired = metadata.set_index(keys).loc[v1.index].reset_index()
    for observable in OBSERVABLES:
        column = f"log_control_coefficient_{observable}"
        paired[f"delta_control_{observable}_V3_minus_V1"] = v3[column].to_numpy(
            float
        ) - v1[column].to_numpy(float)
    viability_column = "delta_viability_percentage_points"
    paired["delta_viability_effect_V3_minus_V1"] = v3[viability_column].to_numpy(
        float
    ) - v1[viability_column].to_numpy(float)

    rows: list[dict[str, object]] = []
    for (condition, reaction_id), group in paired.groupby(
        ["condition", "reaction_id"], sort=False
    ):
        common = {
            "condition": condition,
            "reaction_id": reaction_id,
            "organizational_group": group["organizational_group"].iloc[0],
            "nominal_ode_equation": group["nominal_ode_equation"].iloc[0],
            "n_paired_fits": len(group),
        }
        for output in (*OBSERVABLES, "viability_score"):
            column = (
                f"delta_control_{output}_V3_minus_V1"
                if output != "viability_score"
                else "delta_viability_effect_V3_minus_V1"
            )
            values = group[column].to_numpy(float)
            row = {**common, "output": output, "paired_metric": column}
            add_prefixed_stats(row, "paired_difference", values)
            add_direction_stats(
                row, "paired_difference", values, CONTROL_ZERO_TOLERANCE
            )
            rows.append(row)
    return paired, pd.DataFrame(rows).sort_values(
        ["output", "condition", "reaction_id"], kind="stable"
    )


def build_traffic_control_comparison(
    signalling_summary: pd.DataFrame,
) -> pd.DataFrame:
    path = REACTION_FLUX_OUTPUT / "sankey_flux_width_candidates.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Step 3 input: {path}")
    traffic = pd.read_csv(path)
    traffic = traffic[
        traffic["variant"].isin(VARIANTS)
        & traffic["condition"].isin(CONTROL_CONDITION_NAMES)
        & (~traffic["reaction_id"].isin(BOOKKEEPING_REACTIONS))
    ][
        [
            "variant",
            "condition",
            "reaction_id",
            "candidate_width_median_integrated_absolute_net_activity",
            "candidate_width_q25_integrated_absolute_net_activity",
            "candidate_width_q75_integrated_absolute_net_activity",
        ]
    ]
    if len(traffic) != len(VARIANTS) * len(CONTROL_CONDITIONS) * N_ACTIVE_REACTIONS:
        raise ValueError("Incomplete Step 3 traffic table for Step 4A contexts.")
    return signalling_summary.merge(
        traffic,
        on=["variant", "condition", "reaction_id"],
        how="left",
        validate="many_to_one",
    )


def reaction_order(active_catalog: pd.DataFrame) -> list[int]:
    return active_catalog["reaction_id"].astype(int).tolist()


def reaction_labels(active_catalog: pd.DataFrame) -> list[str]:
    return [
        f"R{int(row.reaction_id)}  {row.nominal_ode_equation.replace('∅', 'loss')}"
        for row in active_catalog.itertuples(index=False)
    ]


def context_columns() -> list[tuple[str, str]]:
    return [
        ("untreated", "V1"),
        ("untreated", "V3"),
        ("alk_inhibition_80", "V1"),
        ("alk_inhibition_80", "V3"),
    ]


def heatmap_panel(
    ax: Any,
    matrix: np.ndarray,
    title: str,
    xlabels: list[str],
    ylabels: list[str],
    colorbar_label: str,
    show_ylabels: bool,
) -> None:
    finite = matrix[np.isfinite(matrix)]
    limit = float(np.max(np.abs(finite))) if len(finite) else 1.0
    if limit == 0.0:
        limit = 1.0
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_title(title)
    ax.set_xticks(np.arange(len(xlabels)), xlabels, fontsize=8)
    ax.set_yticks(np.arange(len(ylabels)))
    if show_ylabels:
        ax.set_yticklabels(ylabels, fontsize=5.8)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label=colorbar_label)


def plot_signalling_control_heatmap(
    summary: pd.DataFrame, active_catalog: pd.DataFrame, output_dir: Path
) -> None:
    reaction_ids = reaction_order(active_catalog)
    labels = reaction_labels(active_catalog)
    columns = context_columns()
    fig, axes = plt.subplots(1, len(OBSERVABLES), figsize=(22, 15), sharey=True)
    for index, (observable, ax) in enumerate(zip(OBSERVABLES, axes)):
        subset = summary[summary["observable"] == observable].set_index(
            ["condition", "variant", "reaction_id"]
        )
        matrix = np.array(
            [
                [
                    subset.loc[
                        (condition, variant, reaction_id),
                        "log_control_coefficient_median",
                    ]
                    for condition, variant in columns
                ]
                for reaction_id in reaction_ids
            ],
            dtype=float,
        )
        heatmap_panel(
            ax,
            matrix,
            OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")),
            [CONTEXT_LABELS[column] for column in columns],
            labels,
            "Median finite log control",
            show_ylabels=index == 0,
        )
    fig.suptitle(
        "Reaction-level signalling control: 10% rate inhibition, median across "
        f"{int(summary['n_fits'].max())} fit(s)",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.025,
        "Positive: inhibiting the reaction lowers the signal. Negative: inhibition raises the signal. "
        "Each observable has its own symmetric colour scale; exact IQR and sign consistency are in the tables.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"signalling_control_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_paired_control_heatmap(
    paired_summary: pd.DataFrame,
    active_catalog: pd.DataFrame,
    output_dir: Path,
) -> None:
    reaction_ids = reaction_order(active_catalog)
    labels = reaction_labels(active_catalog)
    condition_names = list(CONTROL_CONDITION_NAMES)
    condition_labels = ["Untreated", "ALK inhibition 80%"]
    fig, axes = plt.subplots(1, len(OBSERVABLES), figsize=(19, 15), sharey=True)
    for index, (observable, ax) in enumerate(zip(OBSERVABLES, axes)):
        subset = paired_summary[paired_summary["output"] == observable].set_index(
            ["condition", "reaction_id"]
        )
        matrix = np.array(
            [
                [
                    subset.loc[(condition, reaction_id), "paired_difference_median"]
                    for condition in condition_names
                ]
                for reaction_id in reaction_ids
            ],
            dtype=float,
        )
        heatmap_panel(
            ax,
            matrix,
            OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")),
            condition_labels,
            labels,
            "Median V3 − V1 control",
            show_ylabels=index == 0,
        )
    fig.suptitle(
        "Paired variant selectivity of reaction control: V3 minus V1 within fit",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.025,
        "Positive values indicate stronger positive control in V3; negative values indicate stronger positive control in V1. "
        "Exact fit-level direction counts are retained in the summary table.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"paired_v3_minus_v1_signalling_control_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_viability_decomposition_heatmap(
    summary: pd.DataFrame, active_catalog: pd.DataFrame, output_dir: Path
) -> None:
    reaction_ids = reaction_order(active_catalog)
    labels = reaction_labels(active_catalog)
    columns = context_columns()
    metrics = (
        ("delta_viability_median", "Total viability-score change"),
        ("AKT_contribution_median", "AKT contribution"),
        ("ERK_contribution_median", "ERK contribution"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 15), sharey=True)
    for index, ((metric, title), ax) in enumerate(zip(metrics, axes)):
        indexed = summary.set_index(["condition", "variant", "reaction_id"])
        matrix = np.array(
            [
                [
                    indexed.loc[(condition, variant, reaction_id), metric]
                    for condition, variant in columns
                ]
                for reaction_id in reaction_ids
            ],
            dtype=float,
        )
        heatmap_panel(
            ax,
            matrix,
            title,
            [CONTEXT_LABELS[column] for column in columns],
            labels,
            "Median percentage-point change",
            show_ylabels=index == 0,
        )
    fig.suptitle(
        "Existing viability-score response to 10% reaction inhibition",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.025,
        "Negative total change means reaction inhibition lowers the existing score. "
        "AKT + ERK contributions equal the total fit by fit. The readout is unbounded and is not a literal survival probability.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"viability_control_decomposition_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_traffic_vs_control(comparison: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for observable, ax in zip(OBSERVABLES, axes.flat):
        subset = comparison[comparison["observable"] == observable]
        for condition in CONTROL_CONDITION_NAMES:
            for variant in VARIANTS:
                points = subset[
                    (subset["condition"] == condition) & (subset["variant"] == variant)
                ]
                ax.scatter(
                    points["candidate_width_median_integrated_absolute_net_activity"],
                    points["log_control_coefficient_median"],
                    color=VARIANT_COLORS[variant],
                    marker=CONDITION_MARKERS[condition],
                    s=32,
                    alpha=0.62,
                    linewidths=0.3,
                    edgecolors="black",
                )
        unique_top_indices = subset.groupby("reaction_id", sort=False)[
            "log_control_coefficient_median_absolute"
        ].idxmax()
        top = subset.loc[unique_top_indices].nlargest(
            5, "log_control_coefficient_median_absolute"
        )
        for row in top.itertuples(index=False):
            ax.annotate(
                f"R{int(row.reaction_id)}",
                (
                    row.candidate_width_median_integrated_absolute_net_activity,
                    row.log_control_coefficient_median,
                ),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
            )
        ax.set_xscale("log")
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")))
        ax.set_xlabel("Median integrated absolute reaction activity")
        ax.set_ylabel("Median finite log control")
        ax.grid(alpha=0.2)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, label=variant)
        for variant, color in VARIANT_COLORS.items()
    ] + [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="black",
            linestyle="none",
            label="Untreated" if condition == "untreated" else "ALK inhibition 80%",
        )
        for condition, marker in CONDITION_MARKERS.items()
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Pipe width versus signalling leverage: reaction traffic is not reaction control",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"reaction_traffic_vs_signalling_control.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (
        REACTION_CONTROL_OUTPUT
        if not limited_run
        else REACTION_CONTROL_OUTPUT.parent
        / f"reaction_control_smoke_{args.max_fits}_fits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_reaction_catalog()
    active_catalog = active_reaction_catalog(catalog)
    fits = load_accepted_fits(args.max_fits)
    if not limited_run and len(fits) != EXPECTED_FITS:
        raise RuntimeError("A full Step 4A scientific run requires all 42 fits.")
    baseline = load_baseline_reference(fits)
    equation_class, C, V = load_model_equation()
    scale_one_probe = run_scale_one_probe(
        fits,
        baseline,
        equation_class,
        C,
        V,
        int(active_catalog["reaction_id"].iloc[0]),
    )
    print(
        f"Step 4A: {len(fits)} fits × {len(VARIANTS)} variants × "
        f"{len(CONTROL_CONDITIONS)} conditions × {len(active_catalog)} active reactions "
        f"= {len(fits) * len(VARIANTS) * len(CONTROL_CONDITIONS) * len(active_catalog)} perturbed solves.",
        flush=True,
    )
    fit_level, diagnostics = simulate_control_ensemble(
        fits, active_catalog, baseline, equation_class, C, V
    )
    signalling_summary = summarize_signalling_control(fit_level)
    viability_summary = summarize_viability_control(fit_level)
    paired, paired_summary = build_paired_tables(fit_level)
    traffic_control = build_traffic_control_comparison(signalling_summary)

    fit_level.to_csv(
        output_dir / "reaction_control_by_fit.csv.gz",
        index=False,
        compression="gzip",
    )
    signalling_summary.to_csv(
        output_dir / "signalling_control_summary.csv", index=False
    )
    viability_summary.to_csv(output_dir / "viability_control_summary.csv", index=False)
    paired.to_csv(
        output_dir / "paired_v3_minus_v1_control_by_fit.csv.gz",
        index=False,
        compression="gzip",
    )
    paired_summary.to_csv(
        output_dir / "paired_v3_minus_v1_control_summary.csv", index=False
    )
    traffic_control.to_csv(output_dir / "traffic_control_comparison.csv", index=False)
    diagnostics.to_csv(
        output_dir / "solver_diagnostics.csv.gz", index=False, compression="gzip"
    )
    scale_one_probe.to_csv(output_dir / "scale_one_baseline_probe.csv", index=False)

    plot_signalling_control_heatmap(signalling_summary, active_catalog, output_dir)
    plot_paired_control_heatmap(paired_summary, active_catalog, output_dir)
    plot_viability_decomposition_heatmap(viability_summary, active_catalog, output_dir)
    plot_traffic_vs_control(traffic_control, output_dir)

    print(f"Step 4A outputs written to: {output_dir}")
    if limited_run:
        print("Development-only limited run; rerun without --max-fits for science.")
    else:
        print("Full 42-fit reaction-control analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

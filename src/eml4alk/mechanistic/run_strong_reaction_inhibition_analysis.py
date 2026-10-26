#!/usr/bin/env python3
"""Step 4B: selected strong reaction-inhibition analysis.

Seven surviving reactions from the original Step 4A selection are
perturbed one at a time at remaining-rate factors 0.9 and 0.2. Baselines and
both perturbations are solved with tighter tolerances than Steps 2--4A so that
local and strong responses can be compared on the same numerical basis.

The calculation preserves the existing model, fitted parameter sets, initial
conditions, observables, and viability formula. A reaction multiplier is an
idealized intervention on an implemented net rate, not a drug or a protein-
abundance perturbation.
"""

from __future__ import annotations

from .paths import DYNAMICS_TOLERANCE
from .figures import save_figure
import argparse
from collections import defaultdict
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
from .run_reaction_control_analysis import (  # noqa: E402
    CONDITION_MARKERS,
    CONTEXT_LABELS,
    CONTROL_CONDITIONS,
    CONTROL_CONDITION_NAMES,
    VARIANT_COLORS,
    add_direction_stats,
    add_prefixed_stats,
    context_columns,
    load_baseline_reference,
)
from .run_reaction_flux_analysis import load_reaction_catalog  # noqa: E402

from .paths import (  # noqa: E402
    REACTION_CONTROL_OUTPUT,
    STRONG_REACTION_INHIBITION_OUTPUT,
    ensure_output_directories,
)


SELECTED_REACTIONS = (20, 23, 32, 37, 39, 42, 44)
LOCAL_SCALE = 0.9
STRONG_SCALE = 0.2
PERTURBATION_SCALES = (LOCAL_SCALE, STRONG_SCALE)
TIGHT_ATOL = min(DYNAMICS_TOLERANCE, 1e-8)
TIGHT_RTOL = min(DYNAMICS_TOLERANCE, 1e-6)
SIGNAL_POSITIVE_TOLERANCE = 1e-12
ZERO_TOLERANCE = 1e-8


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


def selected_reaction_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    selected = catalog[catalog["reaction_id"].isin(SELECTED_REACTIONS)].copy()
    selected = (
        selected.set_index("reaction_id").loc[list(SELECTED_REACTIONS)].reset_index()
    )
    if len(selected) != len(SELECTED_REACTIONS):
        raise ValueError("The Step 4B reaction catalogue is incomplete.")
    if selected["reaction_id"].duplicated().any():
        raise ValueError("Selected reaction identifiers are not unique.")
    return selected


def solve_tight_trajectory(
    fit: AcceptedFit,
    variant: str,
    condition: Any,
    equation: Any,
    C: Any,
    V: Any,
) -> tuple[np.ndarray, dict[str, object]]:
    """Solve one context and return the four full observable trajectories."""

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
        atol=TIGHT_ATOL,
        rtol=TIGHT_RTOL,
    )
    if not solution.success:
        raise RuntimeError(
            f"Tight ODE solve failed for {fit.fit_id}, {variant}, "
            f"{condition.name}: {solution.message}"
        )
    if solution.y.shape != (V.NUM, len(TIME_SECONDS)):
        raise RuntimeError(f"Unexpected ODE state shape: {solution.y.shape}.")
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError("A tight-tolerance ODE trajectory is non-finite.")
    observables = extract_observables(solution.y, V)
    if not np.all(np.isfinite(observables)):
        raise RuntimeError("A tight-tolerance observable trajectory is non-finite.")
    minimum_state = float(np.min(solution.y))
    diagnostics = {
        "solver_success": True,
        "minimum_state": minimum_state,
        "state_below_minus_1e_6": minimum_state < NEGATIVE_STATE_TOLERANCE,
        "n_function_evaluations": int(solution.nfev),
        "n_jacobian_evaluations": int(solution.njev),
        "n_lu_decompositions": int(solution.nlu),
    }
    return observables, diagnostics


def finite_log_response(baseline: float, perturbed: float, scale: float) -> float:
    if baseline <= SIGNAL_POSITIVE_TOLERANCE or perturbed <= SIGNAL_POSITIVE_TOLERANCE:
        return np.nan
    return float(np.log(perturbed / baseline) / np.log(scale))


def relative_change_percent(baseline: float, perturbed: float) -> float:
    if abs(baseline) <= SIGNAL_POSITIVE_TOLERANCE:
        return np.nan
    return float(100.0 * (perturbed / baseline - 1.0))


def recompute_tight_baselines(
    fits: list[AcceptedFit],
    step2_reference: pd.DataFrame,
    equation_class: Any,
    C: Any,
    V: Any,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[str, str], list[np.ndarray]],
]:
    """Recompute all four Step 4B baselines with the tight solver settings."""

    reference_index = step2_reference.set_index(["fit_id", "variant", "condition"])
    equation = equation_class(perturbation={})
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    trajectories: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    total = len(fits) * len(VARIANTS) * len(CONTROL_CONDITIONS)
    completed = 0

    for fit in fits:
        for variant in VARIANTS:
            for condition in CONTROL_CONDITIONS:
                observable_trajectories, solve_diagnostics = solve_tight_trajectory(
                    fit, variant, condition, equation, C, V
                )
                means = observable_trajectories.mean(axis=1)
                step2 = reference_index.loc[(fit.fit_id, variant, condition.name)]
                row: dict[str, object] = {
                    "fit_id": fit.fit_id,
                    "variant": variant,
                    "condition": condition.name,
                    "with_hrg": condition.with_hrg,
                    "alk_activity": condition.alk_activity,
                    "b_pAKT": fit.b_pakt,
                    "c_pERK": fit.c_perk,
                }
                for observable, mean_value in zip(OBSERVABLES, means):
                    tight = float(mean_value)
                    saved = float(step2[f"baseline_mean_{observable}"])
                    row[f"tight_mean_{observable}"] = tight
                    row[f"step2_mean_{observable}"] = saved
                    row[f"tight_minus_step2_mean_{observable}"] = tight - saved
                rows.append(row)
                trajectories[(variant, condition.name)].append(observable_trajectories)
                diagnostics.append(
                    {
                        "fit_id": fit.fit_id,
                        "variant": variant,
                        "condition": condition.name,
                        "simulation_type": "tight_baseline",
                        "reaction_id": 0,
                        "reaction_scale_factor": 1.0,
                        **solve_diagnostics,
                    }
                )
                completed += 1
                if completed % 25 == 0 or completed == total:
                    print(
                        f"Completed {completed}/{total} tight baseline solves.",
                        flush=True,
                    )

    baseline = pd.DataFrame(rows)
    index = baseline.set_index(["fit_id", "variant", "condition"])
    for row_index, row in baseline.iterrows():
        reference = index.loc[(row.fit_id, row.variant, "untreated")]
        viability, numerator, denominator = safe_linear_viability(
            float(row.tight_mean_pAKT),
            float(row.tight_mean_pERK),
            float(reference.tight_mean_pAKT),
            float(reference.tight_mean_pERK),
            float(row.b_pAKT),
            float(row.c_pERK),
        )
        baseline.loc[row_index, "reference_condition"] = "untreated"
        baseline.loc[row_index, "tight_reference_mean_pAKT"] = float(
            reference.tight_mean_pAKT
        )
        baseline.loc[row_index, "tight_reference_mean_pERK"] = float(
            reference.tight_mean_pERK
        )
        baseline.loc[row_index, "tight_viability_reference_denominator"] = denominator
        baseline.loc[row_index, "tight_linear_score_numerator"] = numerator
        baseline.loc[row_index, "tight_viability_percent"] = viability

    expected = total
    keys = ["fit_id", "variant", "condition"]
    if len(baseline) != expected or baseline.duplicated(keys).any():
        raise RuntimeError("Tight baseline table failed its row-count audit.")
    return baseline, pd.DataFrame(diagnostics), trajectories


def simulate_selected_reactions(
    fits: list[AcceptedFit],
    catalog: pd.DataFrame,
    baseline: pd.DataFrame,
    equation_class: Any,
    C: Any,
    V: Any,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[int, str, str], list[np.ndarray]],
]:
    """Run local and strong one-reaction-at-a-time perturbations."""

    baseline_index = baseline.set_index(["fit_id", "variant", "condition"])
    metadata = catalog.set_index("reaction_id")
    equations = {
        (reaction_id, scale): equation_class(perturbation={reaction_id: scale})
        for reaction_id in SELECTED_REACTIONS
        for scale in PERTURBATION_SCALES
    }
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    strong_trajectories: dict[tuple[int, str, str], list[np.ndarray]] = defaultdict(
        list
    )
    total = (
        len(fits)
        * len(VARIANTS)
        * len(CONTROL_CONDITIONS)
        * len(SELECTED_REACTIONS)
        * len(PERTURBATION_SCALES)
    )
    completed = 0

    for fit in fits:
        for variant in VARIANTS:
            for condition in CONTROL_CONDITIONS:
                reference = baseline_index.loc[(fit.fit_id, variant, condition.name)]
                for reaction_id in SELECTED_REACTIONS:
                    for scale in PERTURBATION_SCALES:
                        trajectories, solve_diagnostics = solve_tight_trajectory(
                            fit,
                            variant,
                            condition,
                            equations[(reaction_id, scale)],
                            C,
                            V,
                        )
                        means = trajectories.mean(axis=1)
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
                            "reaction_scale_factor": scale,
                            "reaction_inhibition_percent": 100.0 * (1.0 - scale),
                        }
                        for observable, perturbed_mean in zip(OBSERVABLES, means):
                            base = float(reference[f"tight_mean_{observable}"])
                            perturbed = float(perturbed_mean)
                            row[f"baseline_mean_{observable}"] = base
                            row[f"perturbed_mean_{observable}"] = perturbed
                            row[f"delta_mean_{observable}"] = perturbed - base
                            row[f"relative_change_{observable}_percent"] = (
                                relative_change_percent(base, perturbed)
                            )
                            row[f"retained_{observable}_percent"] = (
                                100.0 * perturbed / base
                                if abs(base) > SIGNAL_POSITIVE_TOLERANCE
                                else np.nan
                            )
                            row[f"finite_log_response_{observable}"] = (
                                finite_log_response(base, perturbed, scale)
                            )

                        viability, numerator, denominator = safe_linear_viability(
                            float(row["perturbed_mean_pAKT"]),
                            float(row["perturbed_mean_pERK"]),
                            float(reference["tight_reference_mean_pAKT"]),
                            float(reference["tight_reference_mean_pERK"]),
                            fit.b_pakt,
                            fit.c_perk,
                        )
                        expected_denominator = float(
                            reference["tight_viability_reference_denominator"]
                        )
                        if not np.isclose(
                            denominator, expected_denominator, atol=1e-12, rtol=1e-12
                        ):
                            raise RuntimeError("The tight viability reference changed.")
                        baseline_viability = float(reference["tight_viability_percent"])
                        delta_viability = viability - baseline_viability
                        akt_contribution = (
                            100.0
                            * fit.b_pakt
                            * float(row["delta_mean_pAKT"])
                            / denominator
                        )
                        erk_contribution = (
                            100.0
                            * fit.c_perk
                            * float(row["delta_mean_pERK"])
                            / denominator
                        )
                        row.update(
                            {
                                "b_pAKT": fit.b_pakt,
                                "c_pERK": fit.c_perk,
                                "viability_reference_denominator": denominator,
                                "baseline_viability_percent": baseline_viability,
                                "perturbed_linear_score_numerator": numerator,
                                "perturbed_viability_percent": viability,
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
                                "simulation_type": (
                                    "local_10_percent"
                                    if scale == LOCAL_SCALE
                                    else "strong_80_percent"
                                ),
                                "reaction_id": reaction_id,
                                "reaction_scale_factor": scale,
                                **solve_diagnostics,
                            }
                        )
                        if scale == STRONG_SCALE:
                            strong_trajectories[
                                (reaction_id, variant, condition.name)
                            ].append(trajectories)
                        completed += 1
                        if completed % 100 == 0 or completed == total:
                            print(
                                f"Completed {completed}/{total} selected-reaction solves.",
                                flush=True,
                            )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics), strong_trajectories


def build_local_strong_comparison(fit_level: pd.DataFrame) -> pd.DataFrame:
    keys = ["fit_id", "variant", "condition", "reaction_id"]
    metadata_columns = [
        *keys,
        "with_hrg",
        "alk_activity",
        "organizational_group",
        "nominal_ode_equation",
    ]
    local = fit_level[np.isclose(fit_level["reaction_scale_factor"], LOCAL_SCALE)]
    strong = fit_level[np.isclose(fit_level["reaction_scale_factor"], STRONG_SCALE)]
    if len(local) != len(strong):
        raise RuntimeError("Local and strong fit-level tables have different lengths.")
    local = local.set_index(keys).sort_index()
    strong = strong.set_index(keys).sort_index()
    if not local.index.equals(strong.index):
        raise RuntimeError("Local and strong perturbation rows could not be aligned.")

    result = strong[metadata_columns[4:]].reset_index()
    for observable in OBSERVABLES:
        local_control = local[f"finite_log_response_{observable}"].to_numpy(float)
        strong_control = strong[f"finite_log_response_{observable}"].to_numpy(float)
        actual_ratio = strong[f"perturbed_mean_{observable}"].to_numpy(float) / strong[
            f"baseline_mean_{observable}"
        ].to_numpy(float)
        predicted_ratio = np.power(STRONG_SCALE, local_control)
        nonlinear = np.full(len(result), np.nan, dtype=float)
        valid = (actual_ratio > 0.0) & (predicted_ratio > 0.0)
        nonlinear[valid] = np.log(actual_ratio[valid] / predicted_ratio[valid])
        result[f"local_log_response_{observable}"] = local_control
        result[f"strong_log_response_{observable}"] = strong_control
        result[f"strong_minus_local_log_response_{observable}"] = (
            strong_control - local_control
        )
        result[f"strong_relative_change_{observable}_percent"] = strong[
            f"relative_change_{observable}_percent"
        ].to_numpy(float)
        result[f"strong_retained_{observable}_percent"] = 100.0 * actual_ratio
        result[f"strong_predicted_retained_{observable}_percent_from_local"] = (
            100.0 * predicted_ratio
        )
        result[
            f"strong_actual_minus_local_prediction_{observable}_percentage_points"
        ] = 100.0 * (actual_ratio - predicted_ratio)
        result[f"nonlinearity_log_residual_{observable}"] = nonlinear

    for column in (
        "baseline_viability_percent",
        "perturbed_viability_percent",
        "delta_viability_percentage_points",
        "delta_viability_AKT_contribution_percentage_points",
        "delta_viability_ERK_contribution_percentage_points",
    ):
        result[f"local_{column}"] = local[column].to_numpy(float)
        result[f"strong_{column}"] = strong[column].to_numpy(float)
    return result


def compare_tight_local_to_step4a(comparison: pd.DataFrame) -> pd.DataFrame:
    path = REACTION_CONTROL_OUTPUT / "reaction_control_by_fit.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing validated Step 4A fit-level table: {path}")
    step4a = pd.read_csv(path)
    fit_ids = set(comparison["fit_id"])
    step4a = step4a[
        step4a["fit_id"].isin(fit_ids)
        & step4a["reaction_id"].isin(SELECTED_REACTIONS)
        & step4a["variant"].isin(VARIANTS)
        & step4a["condition"].isin(CONTROL_CONDITION_NAMES)
    ]
    keys = ["fit_id", "variant", "condition", "reaction_id"]
    expected = len(comparison)
    if len(step4a) != expected or step4a.duplicated(keys).any():
        raise RuntimeError(
            f"Expected {expected} matching Step 4A rows, found {len(step4a)}."
        )
    columns = keys + [f"log_control_coefficient_{name}" for name in OBSERVABLES]
    step4a = step4a[columns].rename(
        columns={
            f"log_control_coefficient_{name}": f"step4a_log_response_{name}"
            for name in OBSERVABLES
        }
    )
    joined = comparison[
        keys + [f"local_log_response_{name}" for name in OBSERVABLES]
    ].merge(step4a, on=keys, how="left", validate="one_to_one")
    for observable in OBSERVABLES:
        joined[f"tight_minus_step4a_log_response_{observable}"] = (
            joined[f"local_log_response_{observable}"]
            - joined[f"step4a_log_response_{observable}"]
        )
    return joined


def summarize_signalling(comparison: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "variant",
        "condition",
        "with_hrg",
        "alk_activity",
        "reaction_id",
        "organizational_group",
        "nominal_ode_equation",
    ]
    metric_templates = {
        "local_log_response": "local_log_response_{observable}",
        "strong_log_response": "strong_log_response_{observable}",
        "strong_minus_local_log_response": "strong_minus_local_log_response_{observable}",
        "strong_relative_change_percent": "strong_relative_change_{observable}_percent",
        "strong_retained_percent": "strong_retained_{observable}_percent",
        "predicted_retained_percent_from_local": (
            "strong_predicted_retained_{observable}_percent_from_local"
        ),
        "actual_minus_prediction_percentage_points": (
            "strong_actual_minus_local_prediction_{observable}_percentage_points"
        ),
        "nonlinearity_log_residual": "nonlinearity_log_residual_{observable}",
    }
    rows: list[dict[str, object]] = []
    for keys, group in comparison.groupby(group_columns, sort=False):
        metadata = dict(zip(group_columns, keys))
        for observable in OBSERVABLES:
            row = {**metadata, "observable": observable, "n_fits": len(group)}
            for prefix, template in metric_templates.items():
                values = group[template.format(observable=observable)].to_numpy(float)
                add_prefixed_stats(row, prefix, values)
            add_direction_stats(
                row,
                "strong_relative_change",
                group[f"strong_relative_change_{observable}_percent"].to_numpy(float),
                ZERO_TOLERANCE,
            )
            add_direction_stats(
                row,
                "nonlinearity_log_residual",
                group[f"nonlinearity_log_residual_{observable}"].to_numpy(float),
                ZERO_TOLERANCE,
            )
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_median_absolute_strong_response_within_context_output"] = (
        summary.groupby(["variant", "condition", "observable"], sort=False)[
            "strong_relative_change_percent_median_absolute"
        ].rank(method="min", ascending=False)
    )
    return summary.sort_values(
        ["observable", "condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def summarize_viability(comparison: pd.DataFrame) -> pd.DataFrame:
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
        "strong_delta_viability": "strong_delta_viability_percentage_points",
        "strong_AKT_contribution": (
            "strong_delta_viability_AKT_contribution_percentage_points"
        ),
        "strong_ERK_contribution": (
            "strong_delta_viability_ERK_contribution_percentage_points"
        ),
        "local_delta_viability": "local_delta_viability_percentage_points",
    }
    rows: list[dict[str, object]] = []
    for keys, group in comparison.groupby(group_columns, sort=False):
        row = dict(zip(group_columns, keys))
        row["n_fits"] = len(group)
        for prefix, column in metrics.items():
            values = group[column].to_numpy(float)
            add_prefixed_stats(row, prefix, values)
            add_direction_stats(row, prefix, values, ZERO_TOLERANCE)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_median_absolute_strong_viability_effect_within_context"] = (
        summary.groupby(["variant", "condition"], sort=False)[
            "strong_delta_viability_median_absolute"
        ].rank(method="min", ascending=False)
    )
    return summary.sort_values(
        ["condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def build_paired_tables(
    comparison: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["fit_id", "condition", "reaction_id"]
    metadata = comparison[
        keys + ["organizational_group", "nominal_ode_equation"]
    ].drop_duplicates(keys)
    v1 = comparison[comparison["variant"] == "V1"].set_index(keys).sort_index()
    v3 = comparison[comparison["variant"] == "V3"].set_index(keys).sort_index()
    if not v1.index.equals(v3.index):
        raise RuntimeError("V1 and V3 strong-response rows could not be aligned.")
    paired = metadata.set_index(keys).loc[v1.index].reset_index()
    for observable in OBSERVABLES:
        for metric in (
            "strong_relative_change_{observable}_percent",
            "strong_log_response_{observable}",
            "nonlinearity_log_residual_{observable}",
        ):
            column = metric.format(observable=observable)
            paired[f"{column}_V3_minus_V1"] = v3[column].to_numpy(float) - v1[
                column
            ].to_numpy(float)
    viability_column = "strong_delta_viability_percentage_points"
    paired[f"{viability_column}_V3_minus_V1"] = v3[viability_column].to_numpy(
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
        for observable in OBSERVABLES:
            for metric_name, column in (
                (
                    "strong_relative_change_percent",
                    f"strong_relative_change_{observable}_percent_V3_minus_V1",
                ),
                (
                    "strong_log_response",
                    f"strong_log_response_{observable}_V3_minus_V1",
                ),
                (
                    "nonlinearity_log_residual",
                    f"nonlinearity_log_residual_{observable}_V3_minus_V1",
                ),
            ):
                values = group[column].to_numpy(float)
                row = {
                    **common,
                    "output": observable,
                    "paired_metric": metric_name,
                }
                add_prefixed_stats(row, "paired_difference", values)
                add_direction_stats(row, "paired_difference", values, ZERO_TOLERANCE)
                rows.append(row)
        values = group[f"{viability_column}_V3_minus_V1"].to_numpy(float)
        row = {
            **common,
            "output": "viability_score",
            "paired_metric": "strong_delta_viability_percentage_points",
        }
        add_prefixed_stats(row, "paired_difference", values)
        add_direction_stats(row, "paired_difference", values, ZERO_TOLERANCE)
        rows.append(row)
    return paired, pd.DataFrame(rows).sort_values(
        ["paired_metric", "output", "condition", "reaction_id"], kind="stable"
    )


def summarize_trajectories(
    baseline_trajectories: dict[tuple[str, str], list[np.ndarray]],
    strong_trajectories: dict[tuple[int, str, str], list[np.ndarray]],
    catalog: pd.DataFrame,
) -> pd.DataFrame:
    metadata = catalog.set_index("reaction_id")
    frames: list[pd.DataFrame] = []

    def append_group(
        arrays: list[np.ndarray],
        simulation_type: str,
        reaction_id: int,
        variant: str,
        condition: str,
    ) -> None:
        stack = np.stack(arrays, axis=0)
        for observable_index, observable in enumerate(OBSERVABLES):
            values = stack[:, observable_index, :]
            frame = pd.DataFrame(
                {
                    "simulation_type": simulation_type,
                    "reaction_id": reaction_id,
                    "variant": variant,
                    "condition": condition,
                    "observable": observable,
                    "time_seconds": TIME_SECONDS,
                    "n_fits": len(arrays),
                    "mean": values.mean(axis=0),
                    "std_ddof0": values.std(axis=0, ddof=0),
                    "median": np.median(values, axis=0),
                    "q25": np.quantile(values, 0.25, axis=0),
                    "q75": np.quantile(values, 0.75, axis=0),
                }
            )
            if reaction_id == 0:
                frame["nominal_ode_equation"] = "none (tight baseline)"
                frame["reaction_scale_factor"] = 1.0
            else:
                frame["nominal_ode_equation"] = metadata.loc[
                    reaction_id, "nominal_ode_equation"
                ]
                frame["reaction_scale_factor"] = STRONG_SCALE
            frames.append(frame)

    for (variant, condition), arrays in baseline_trajectories.items():
        append_group(arrays, "tight_baseline", 0, variant, condition)
    for (reaction_id, variant, condition), arrays in strong_trajectories.items():
        append_group(arrays, "strong_80_percent", reaction_id, variant, condition)
    return pd.concat(frames, ignore_index=True)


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
        ax.set_yticklabels(ylabels, fontsize=7.5)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.025, label=colorbar_label)


def reaction_labels(catalog: pd.DataFrame) -> list[str]:
    return [
        f"R{int(row.reaction_id)}  {row.nominal_ode_equation}"
        for row in catalog.itertuples(index=False)
    ]


def plot_strong_response_heatmap(
    summary: pd.DataFrame, catalog: pd.DataFrame, output_dir: Path
) -> None:
    columns = context_columns()
    labels = reaction_labels(catalog)
    fig, axes = plt.subplots(1, 4, figsize=(21, 7), sharey=True)
    for index, (observable, ax) in enumerate(zip(OBSERVABLES, axes)):
        subset = summary[summary["observable"] == observable].set_index(
            ["condition", "variant", "reaction_id"]
        )
        matrix = np.array(
            [
                [
                    subset.loc[
                        (condition, variant, reaction_id),
                        "strong_relative_change_percent_median",
                    ]
                    for condition, variant in columns
                ]
                for reaction_id in SELECTED_REACTIONS
            ]
        )
        heatmap_panel(
            ax,
            matrix,
            OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")),
            [CONTEXT_LABELS[column] for column in columns],
            labels,
            "Median signal change (%)",
            index == 0,
        )
    fig.suptitle("Selected-reaction response to 80% rate inhibition", fontsize=15)
    fig.text(
        0.5,
        0.02,
        "Negative values mean that inhibiting the row reaction lowers the signal. "
        "Each output has its own symmetric colour scale; exact IQR and direction counts are in the table.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"strong_80_signalling_response_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_local_vs_strong(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for observable, ax in zip(OBSERVABLES, axes.flat):
        subset = summary[summary["observable"] == observable]
        for row in subset.itertuples(index=False):
            ax.scatter(
                row.local_log_response_median,
                row.strong_log_response_median,
                color=VARIANT_COLORS[row.variant],
                marker=CONDITION_MARKERS[row.condition],
                s=46,
                alpha=0.75,
                edgecolors="black",
                linewidths=0.35,
            )
        annotation_indices = subset.groupby("reaction_id", sort=False)[
            "nonlinearity_log_residual_median_absolute"
        ].idxmax()
        annotations = subset.loc[annotation_indices]
        annotations = annotations[
            (annotations["local_log_response_median"].abs() >= 0.1)
            | (annotations["strong_log_response_median"].abs() >= 0.1)
        ]
        for row in annotations.itertuples(index=False):
            ax.annotate(
                f"R{int(row.reaction_id)}",
                (row.local_log_response_median, row.strong_log_response_median),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
            )
        finite = subset[
            ["local_log_response_median", "strong_log_response_median"]
        ].to_numpy(float)
        finite = finite[np.isfinite(finite)]
        limit = max(1.0, float(np.max(np.abs(finite))) if len(finite) else 1.0)
        ax.plot([-limit, limit], [-limit, limit], "--", color="black", linewidth=0.9)
        ax.axhline(0.0, color="grey", linewidth=0.6)
        ax.axvline(0.0, color="grey", linewidth=0.6)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")))
        ax.set_xlabel("Tight local coefficient, scale 0.9")
        ax.set_ylabel("Strong finite coefficient, scale 0.2")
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
        "Local control versus response to strong reaction inhibition", fontsize=15
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"local_vs_strong_log_response.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_nonlinearity_heatmap(
    summary: pd.DataFrame, catalog: pd.DataFrame, output_dir: Path
) -> None:
    columns = context_columns()
    labels = reaction_labels(catalog)
    fig, axes = plt.subplots(1, 4, figsize=(21, 7), sharey=True)
    for index, (observable, ax) in enumerate(zip(OBSERVABLES, axes)):
        subset = summary[summary["observable"] == observable].set_index(
            ["condition", "variant", "reaction_id"]
        )
        matrix = np.array(
            [
                [
                    subset.loc[
                        (condition, variant, reaction_id),
                        "nonlinearity_log_residual_median",
                    ]
                    for condition, variant in columns
                ]
                for reaction_id in SELECTED_REACTIONS
            ]
        )
        heatmap_panel(
            ax,
            matrix,
            OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")),
            [CONTEXT_LABELS[column] for column in columns],
            labels,
            "Median log(actual / local prediction)",
            index == 0,
        )
    fig.suptitle(
        "Departure of the 80% response from local log-linear prediction", fontsize=15
    )
    fig.text(
        0.5,
        0.02,
        "Positive: more signal remains than locally predicted (buffering). "
        "Negative: less signal remains than predicted (amplification).",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"strong_80_nonlinearity_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_paired_response_heatmap(
    paired_summary: pd.DataFrame, catalog: pd.DataFrame, output_dir: Path
) -> None:
    subset_metric = paired_summary[
        paired_summary["paired_metric"] == "strong_relative_change_percent"
    ]
    labels = reaction_labels(catalog)
    condition_labels = ["Untreated", "ALK inhibition 80%"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 7), sharey=True)
    for index, (observable, ax) in enumerate(zip(OBSERVABLES, axes)):
        subset = subset_metric[subset_metric["output"] == observable].set_index(
            ["condition", "reaction_id"]
        )
        matrix = np.array(
            [
                [
                    subset.loc[(condition, reaction_id), "paired_difference_median"]
                    for condition in CONTROL_CONDITION_NAMES
                ]
                for reaction_id in SELECTED_REACTIONS
            ]
        )
        heatmap_panel(
            ax,
            matrix,
            OBSERVABLE_LABELS.get(observable, observable.replace("_", " ")),
            condition_labels,
            labels,
            "Median V3 − V1 signal change (points)",
            index == 0,
        )
    fig.suptitle(
        "Paired V3-minus-V1 selectivity of the 80% reaction response", fontsize=15
    )
    fig.text(
        0.5,
        0.02,
        "Negative values mean a larger percentage signal reduction in V3; "
        "positive values mean a larger reduction in V1.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"paired_v3_minus_v1_strong_80_response_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_viability_heatmap(
    summary: pd.DataFrame, catalog: pd.DataFrame, output_dir: Path
) -> None:
    columns = context_columns()
    labels = reaction_labels(catalog)
    metrics = (
        ("strong_delta_viability_median", "Total viability-score change"),
        ("strong_AKT_contribution_median", "AKT contribution"),
        ("strong_ERK_contribution_median", "ERK contribution"),
    )
    indexed = summary.set_index(["condition", "variant", "reaction_id"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True)
    for index, ((metric, title), ax) in enumerate(zip(metrics, axes)):
        matrix = np.array(
            [
                [
                    indexed.loc[(condition, variant, reaction_id), metric]
                    for condition, variant in columns
                ]
                for reaction_id in SELECTED_REACTIONS
            ]
        )
        heatmap_panel(
            ax,
            matrix,
            title,
            [CONTEXT_LABELS[column] for column in columns],
            labels,
            "Median score change (percentage points)",
            index == 0,
        )
    fig.suptitle(
        "Existing viability-score response to 80% reaction inhibition", fontsize=15
    )
    fig.text(
        0.5,
        0.02,
        "Negative total change means inhibition lowers the unbounded existing score. "
        "AKT and ERK contributions sum exactly fit by fit; values are not survival probabilities.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"strong_80_viability_decomposition_heatmap.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def summarize_tolerance_comparison(table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for observable in OBSERVABLES:
        values = table[f"tight_minus_step4a_log_response_{observable}"].to_numpy(float)
        row: dict[str, object] = {"observable": observable}
        add_prefixed_stats(row, "tight_minus_step4a_log_response", values)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (
        STRONG_REACTION_INHIBITION_OUTPUT
        if not limited_run
        else STRONG_REACTION_INHIBITION_OUTPUT.parent
        / f"strong_reaction_inhibition_smoke_{args.max_fits}_fits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fits = load_accepted_fits(args.max_fits)
    if not limited_run and len(fits) != EXPECTED_FITS:
        raise RuntimeError("A full Step 4B scientific run requires all 42 fits.")
    catalog = selected_reaction_catalog(load_reaction_catalog())
    step2_reference = load_baseline_reference(fits)
    equation_class, C, V = load_model_equation()

    print(
        f"Step 4B tight run: {len(fits)} fits, {len(SELECTED_REACTIONS)} reactions, "
        f"scales {PERTURBATION_SCALES}, {len(VARIANTS)} variants, "
        f"{len(CONTROL_CONDITIONS)} backgrounds.",
        flush=True,
    )
    baseline, baseline_diagnostics, baseline_trajectories = recompute_tight_baselines(
        fits, step2_reference, equation_class, C, V
    )
    fit_level, perturbed_diagnostics, strong_trajectories = simulate_selected_reactions(
        fits, catalog, baseline, equation_class, C, V
    )
    diagnostics = pd.concat(
        [baseline_diagnostics, perturbed_diagnostics], ignore_index=True
    )
    comparison = build_local_strong_comparison(fit_level)
    tolerance_comparison = compare_tight_local_to_step4a(comparison)
    tolerance_summary = summarize_tolerance_comparison(tolerance_comparison)
    signalling_summary = summarize_signalling(comparison)
    viability_summary = summarize_viability(comparison)
    paired, paired_summary = build_paired_tables(comparison)
    trajectory_summary = summarize_trajectories(
        baseline_trajectories, strong_trajectories, catalog
    )

    baseline.to_csv(
        output_dir / "tight_baseline_by_fit.csv.gz", index=False, compression="gzip"
    )
    fit_level.to_csv(
        output_dir / "selected_reaction_responses_by_fit.csv.gz",
        index=False,
        compression="gzip",
    )
    comparison.to_csv(
        output_dir / "local_vs_strong_by_fit.csv.gz", index=False, compression="gzip"
    )
    signalling_summary.to_csv(output_dir / "strong_signalling_summary.csv", index=False)
    viability_summary.to_csv(output_dir / "strong_viability_summary.csv", index=False)
    paired.to_csv(
        output_dir / "paired_v3_minus_v1_strong_by_fit.csv.gz",
        index=False,
        compression="gzip",
    )
    paired_summary.to_csv(
        output_dir / "paired_v3_minus_v1_strong_summary.csv", index=False
    )
    tolerance_comparison.to_csv(
        output_dir / "tight_local_vs_step4a_by_fit.csv.gz",
        index=False,
        compression="gzip",
    )
    tolerance_summary.to_csv(
        output_dir / "tight_local_vs_step4a_summary.csv", index=False
    )
    trajectory_summary.to_csv(
        output_dir / "strong_trajectory_summary.csv.gz",
        index=False,
        compression="gzip",
    )
    diagnostics.to_csv(
        output_dir / "solver_diagnostics.csv.gz", index=False, compression="gzip"
    )

    plot_strong_response_heatmap(signalling_summary, catalog, output_dir)
    plot_local_vs_strong(signalling_summary, output_dir)
    plot_nonlinearity_heatmap(signalling_summary, catalog, output_dir)
    plot_paired_response_heatmap(paired_summary, catalog, output_dir)
    plot_viability_heatmap(viability_summary, catalog, output_dir)

    print(f"Step 4B outputs written to: {output_dir}")
    if limited_run:
        print("Development-only limited run; rerun without --max-fits for science.")
    else:
        print("Full 42-fit strong reaction-inhibition analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

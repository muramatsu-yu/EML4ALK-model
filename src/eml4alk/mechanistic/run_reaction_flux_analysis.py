#!/usr/bin/env python3
"""Step 3: dynamic reaction-flux analysis of the fitted ODE ensemble.

The driver repeats the Step 2 fit/variant/condition simulations and evaluates
the 45 source-defined net rate laws at every time point. It measures reaction
traffic; it does not calculate sensitivity, control coefficients, variance
contributions, or a final Sankey diagram. Integrated ensemble summaries use
median/IQR as the primary display and retain mean/SD for auditability.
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

from .run_baseline_ensemble import (  # noqa: E402
    CONDITIONS,
    EXPECTED_FITS,
    NEGATIVE_STATE_TOLERANCE,
    TIME_SECONDS,
    VARIANTS,
    AcceptedFit,
    apply_context,
    load_accepted_fits,
    load_model_equation,
)
from .model_access import N_REACTIONS
from .paths import (  # noqa: E402
    MODEL_DICTIONARY_OUTPUT,
    REACTION_FLUX_OUTPUT,
    ensure_output_directories,
)


RATE_ZERO_TOLERANCE = 1e-12
INTEGRATED_ZERO_TOLERANCE = 1e-9
BOOKKEEPING_REACTIONS = (52, 53, 54, 55)
SELECTED_REACTIONS = (20, 23, 32, 35, 37, 39, 42, 44)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-fits",
        type=int,
        default=None,
        help=(
            "Development-only limit. Omit for the scientific run using all 42 "
            "accepted fits. Limited runs use a separate output folder."
        ),
    )
    parser.add_argument(
        "--reuse-fit-level",
        action="store_true",
        help=(
            "Rebuild robust integrated summaries and figures from the existing "
            "42-fit table without repeating the ODE solves. Cannot be combined "
            "with --max-fits."
        ),
    )
    return parser.parse_args()


def load_reaction_catalog() -> pd.DataFrame:
    path = MODEL_DICTIONARY_OUTPUT / "reaction_catalog.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/build_model_dictionary.py first."
        )
    catalog = pd.read_csv(path)
    required = {
        "reaction_id",
        "organizational_group",
        "nominal_ode_equation",
        "rate_law",
        "stoichiometric_changes",
        "all_referenced_parameters_zero_at_default",
    }
    missing = required.difference(catalog.columns)
    if missing:
        raise ValueError(f"Reaction catalog is missing columns: {sorted(missing)}")
    if len(catalog) != N_REACTIONS or catalog["reaction_id"].duplicated().any():
        raise ValueError(
            "Expected 45 uniquely indexed reactions in the Step 1 catalog."
        )
    return catalog.sort_values("reaction_id", kind="stable").reset_index(drop=True)


def update_moments(
    mean: np.ndarray,
    m2: np.ndarray,
    count: int,
    observation: np.ndarray,
) -> None:
    """Update array-valued Welford population moments in place."""

    delta = observation - mean
    mean += delta / count
    m2 += delta * (observation - mean)


def solve_and_evaluate_flux(
    fit: AcceptedFit,
    variant: str,
    condition: Any,
    equation: Any,
    C: Any,
    V: Any,
    reaction_ids: tuple[int, ...],
) -> tuple[np.ndarray, dict[str, object]]:
    """Solve one context and evaluate every source net rate law."""

    parameters, initial_values = apply_context(
        fit.parameters,
        fit.initial_values,
        variant,
        condition,
        C,
        V,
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
        raise RuntimeError(
            f"Unexpected solution shape for {fit.fit_id}, {variant}, "
            f"{condition.name}: {solution.y.shape}."
        )
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError(
            f"Non-finite state for {fit.fit_id}, {variant}, {condition.name}."
        )

    flux = np.empty((len(reaction_ids), len(TIME_SECONDS)), dtype=float)
    for time_index, time in enumerate(TIME_SECONDS):
        rates = equation.flux(float(time), solution.y[:, time_index], parameters)
        if time_index == 0 and tuple(sorted(rates)) != reaction_ids:
            raise RuntimeError(
                "ReactionNetwork.flux() returned an unexpected index set."
            )
        flux[:, time_index] = [rates[reaction_id] for reaction_id in reaction_ids]
    if not np.all(np.isfinite(flux)):
        raise RuntimeError(
            f"Non-finite rate for {fit.fit_id}, {variant}, {condition.name}."
        )

    minimum_state = float(np.min(solution.y))
    diagnostics = {
        "fit_id": fit.fit_id,
        "variant": variant,
        "condition": condition.name,
        "solver_success": True,
        "n_time_points": int(solution.y.shape[1]),
        "minimum_state": minimum_state,
        "state_below_minus_1e_6": minimum_state < NEGATIVE_STATE_TOLERANCE,
        "maximum_absolute_net_rate": float(np.max(np.abs(flux))),
        "n_function_evaluations": int(solution.nfev),
        "n_jacobian_evaluations": int(solution.njev),
        "n_lu_decompositions": int(solution.nlu),
    }
    return flux, diagnostics


def flux_metrics(flux: np.ndarray) -> dict[str, np.ndarray]:
    """Calculate signed and absolute net-flux summaries for all reactions."""

    duration = float(TIME_SECONDS[-1] - TIME_SECONDS[0])
    integrated_net = np.trapezoid(flux, TIME_SECONDS, axis=1)
    integrated_absolute = np.trapezoid(np.abs(flux), TIME_SECONDS, axis=1)
    peak_indices = np.argmax(np.abs(flux), axis=1)
    peak_absolute = np.max(np.abs(flux), axis=1)
    positive = flux > RATE_ZERO_TOLERANCE
    negative = flux < -RATE_ZERO_TOLERANCE
    near_zero = ~(positive | negative)
    return {
        "integrated_net_flux": integrated_net,
        "integrated_absolute_net_activity": integrated_absolute,
        "time_mean_net_rate": integrated_net / duration,
        "time_mean_absolute_net_rate": integrated_absolute / duration,
        "peak_absolute_net_rate": peak_absolute,
        "peak_absolute_rate_time_seconds": TIME_SECONDS[peak_indices],
        "fraction_time_positive": positive.mean(axis=1),
        "fraction_time_negative": negative.mean(axis=1),
        "fraction_time_near_zero": near_zero.mean(axis=1),
        "sign_reversing": positive.any(axis=1) & negative.any(axis=1),
    }


def net_direction(values: np.ndarray) -> np.ndarray:
    return np.where(
        values > INTEGRATED_ZERO_TOLERANCE,
        "positive",
        np.where(values < -INTEGRATED_ZERO_TOLERANCE, "negative", "zero"),
    )


def direction_consistency(
    values: np.ndarray,
    tolerance: float = INTEGRATED_ZERO_TOLERANCE,
) -> dict[str, object]:
    """Describe fit-level sign agreement without imposing a robustness cutoff."""

    finite = values[np.isfinite(values)]
    n = len(finite)
    if n == 0:
        return {
            "n_finite": 0,
            "n_negative": 0,
            "n_positive": 0,
            "n_zero": 0,
            "fraction_negative": np.nan,
            "fraction_positive": np.nan,
            "fraction_zero": np.nan,
            "majority_direction": "undefined",
            "majority_direction_fraction": np.nan,
            "majority_direction_count": 0,
            "direction_tied": False,
            "direction_unanimous": False,
        }

    counts = np.array(
        [
            np.count_nonzero(finite < -tolerance),
            np.count_nonzero(finite > tolerance),
            np.count_nonzero(np.abs(finite) <= tolerance),
        ],
        dtype=int,
    )
    labels = np.array(["negative", "positive", "zero"], dtype=object)
    maximum = int(counts.max())
    tied = int(np.count_nonzero(counts == maximum)) > 1
    majority = "ambiguous" if tied else str(labels[int(np.argmax(counts))])
    return {
        "n_finite": n,
        "n_negative": int(counts[0]),
        "n_positive": int(counts[1]),
        "n_zero": int(counts[2]),
        "fraction_negative": float(counts[0] / n),
        "fraction_positive": float(counts[1] / n),
        "fraction_zero": float(counts[2] / n),
        "majority_direction": majority,
        "majority_direction_fraction": float(maximum / n),
        "majority_direction_count": maximum,
        "direction_tied": tied,
        "direction_unanimous": maximum == n,
    }


def simulate_flux_ensemble(
    fits: list[AcceptedFit],
    equation_class: Any,
    C: Any,
    V: Any,
    reaction_ids: tuple[int, ...],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run all contexts and calculate online time-resolved moments."""

    n_fits = len(fits)
    n_variants = len(VARIANTS)
    n_conditions = len(CONDITIONS)
    n_reactions = len(reaction_ids)
    n_time = len(TIME_SECONDS)

    time_mean = np.zeros((n_variants, n_conditions, n_reactions, n_time), dtype=float)
    time_m2 = np.zeros_like(time_mean)
    paired_mean = np.zeros((n_conditions, n_reactions, n_time), dtype=float)
    paired_m2 = np.zeros_like(paired_mean)
    integrated_net = np.empty(
        (n_fits, n_variants, n_conditions, n_reactions), dtype=float
    )
    integrated_activity = np.empty_like(integrated_net)
    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    equation = equation_class(perturbation={})
    completed = 0
    total = n_fits * n_variants * n_conditions

    for fit_index, fit in enumerate(fits):
        fit_flux = np.empty(
            (n_variants, n_conditions, n_reactions, n_time), dtype=float
        )
        for variant_index, variant in enumerate(VARIANTS):
            for condition_index, condition in enumerate(CONDITIONS):
                flux, diagnostics = solve_and_evaluate_flux(
                    fit,
                    variant,
                    condition,
                    equation,
                    C,
                    V,
                    reaction_ids,
                )
                fit_flux[variant_index, condition_index] = flux
                update_moments(
                    time_mean[variant_index, condition_index],
                    time_m2[variant_index, condition_index],
                    fit_index + 1,
                    flux,
                )
                metrics = flux_metrics(flux)
                integrated_net[fit_index, variant_index, condition_index] = metrics[
                    "integrated_net_flux"
                ]
                integrated_activity[fit_index, variant_index, condition_index] = (
                    metrics["integrated_absolute_net_activity"]
                )
                directions = net_direction(metrics["integrated_net_flux"])
                for reaction_index, reaction_id in enumerate(reaction_ids):
                    metric_rows.append(
                        {
                            "fit_id": fit.fit_id,
                            "variant": variant,
                            "condition": condition.name,
                            "with_hrg": condition.with_hrg,
                            "alk_activity": condition.alk_activity,
                            "reaction_id": reaction_id,
                            "integrated_net_flux": metrics["integrated_net_flux"][
                                reaction_index
                            ],
                            "integrated_absolute_net_activity": metrics[
                                "integrated_absolute_net_activity"
                            ][reaction_index],
                            "time_mean_net_rate": metrics["time_mean_net_rate"][
                                reaction_index
                            ],
                            "time_mean_absolute_net_rate": metrics[
                                "time_mean_absolute_net_rate"
                            ][reaction_index],
                            "peak_absolute_net_rate": metrics["peak_absolute_net_rate"][
                                reaction_index
                            ],
                            "peak_absolute_rate_time_seconds": metrics[
                                "peak_absolute_rate_time_seconds"
                            ][reaction_index],
                            "fraction_time_positive": metrics["fraction_time_positive"][
                                reaction_index
                            ],
                            "fraction_time_negative": metrics["fraction_time_negative"][
                                reaction_index
                            ],
                            "fraction_time_near_zero": metrics[
                                "fraction_time_near_zero"
                            ][reaction_index],
                            "sign_reversing": bool(
                                metrics["sign_reversing"][reaction_index]
                            ),
                            "integrated_net_direction": directions[reaction_index],
                        }
                    )
                diagnostic_rows.append(diagnostics)
                completed += 1
                if completed % 30 == 0 or completed == total:
                    print(
                        f"Completed {completed}/{total} ODE + flux evaluations.",
                        flush=True,
                    )

        paired_flux = fit_flux[1] - fit_flux[0]
        update_moments(paired_mean, paired_m2, fit_index + 1, paired_flux)

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(diagnostic_rows),
        time_mean,
        np.sqrt(time_m2 / n_fits),
        paired_mean,
        np.sqrt(paired_m2 / n_fits),
    )


def summarize_integrated_flux(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    value_columns = (
        "integrated_net_flux",
        "integrated_absolute_net_activity",
        "time_mean_net_rate",
        "time_mean_absolute_net_rate",
        "peak_absolute_net_rate",
    )
    group_columns = [
        "variant",
        "condition",
        "with_hrg",
        "alk_activity",
        "reaction_id",
    ]
    for keys, group in frame.groupby(group_columns, sort=False):
        row = dict(zip(group_columns, keys))
        row["n_fits"] = len(group)
        for column in value_columns:
            values = group[column].to_numpy(float)
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std_ddof0"] = float(values.std(ddof=0))
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_q25"] = float(np.quantile(values, 0.25))
            row[f"{column}_q75"] = float(np.quantile(values, 0.75))
        row["fraction_fits_net_positive"] = float(
            (group["integrated_net_direction"] == "positive").mean()
        )
        row["fraction_fits_net_negative"] = float(
            (group["integrated_net_direction"] == "negative").mean()
        )
        row["fraction_fits_net_zero"] = float(
            (group["integrated_net_direction"] == "zero").mean()
        )
        row["fraction_fits_sign_reversing"] = float(group["sign_reversing"].mean())
        for column in (
            "fraction_time_positive",
            "fraction_time_negative",
            "fraction_time_near_zero",
        ):
            row[f"mean_{column}"] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_time_summary(
    mean: np.ndarray,
    std: np.ndarray,
    reaction_ids: tuple[int, ...],
    n_fits: int,
) -> pd.DataFrame:
    n_rows = len(VARIANTS) * len(CONDITIONS) * len(reaction_ids) * len(TIME_SECONDS)
    return pd.DataFrame(
        {
            "variant": np.repeat(
                VARIANTS, len(CONDITIONS) * len(reaction_ids) * len(TIME_SECONDS)
            ),
            "condition": np.tile(
                np.repeat(
                    [condition.name for condition in CONDITIONS],
                    len(reaction_ids) * len(TIME_SECONDS),
                ),
                len(VARIANTS),
            ),
            "reaction_id": np.tile(
                np.repeat(reaction_ids, len(TIME_SECONDS)),
                len(VARIANTS) * len(CONDITIONS),
            ),
            "time_seconds": np.tile(
                TIME_SECONDS,
                len(VARIANTS) * len(CONDITIONS) * len(reaction_ids),
            ),
            "n_fits": np.full(n_rows, n_fits, dtype=int),
            "mean_net_rate": mean.reshape(-1),
            "std_net_rate_ddof0": std.reshape(-1),
        }
    )


def build_paired_time_summary(
    mean: np.ndarray,
    std: np.ndarray,
    reaction_ids: tuple[int, ...],
    n_fits: int,
) -> pd.DataFrame:
    n_rows = len(CONDITIONS) * len(reaction_ids) * len(TIME_SECONDS)
    return pd.DataFrame(
        {
            "condition": np.repeat(
                [condition.name for condition in CONDITIONS],
                len(reaction_ids) * len(TIME_SECONDS),
            ),
            "reaction_id": np.tile(
                np.repeat(reaction_ids, len(TIME_SECONDS)), len(CONDITIONS)
            ),
            "time_seconds": np.tile(TIME_SECONDS, len(CONDITIONS) * len(reaction_ids)),
            "n_paired_fits": np.full(n_rows, n_fits, dtype=int),
            "mean_delta_net_rate_V3_minus_V1": mean.reshape(-1),
            "std_delta_net_rate_ddof0": std.reshape(-1),
        }
    )


def build_paired_integrated_table(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "fit_id",
        "condition",
        "with_hrg",
        "alk_activity",
        "reaction_id",
    ]
    values = ["integrated_net_flux", "integrated_absolute_net_activity"]
    pivot = frame.pivot(index=keys, columns="variant", values=values).reset_index()
    pivot.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else column
        for column in pivot.columns
    ]
    pivot = pivot.rename(
        columns={
            "integrated_net_flux_V1": "integrated_net_flux_V1",
            "integrated_net_flux_V3": "integrated_net_flux_V3",
            "integrated_absolute_net_activity_V1": "integrated_absolute_net_activity_V1",
            "integrated_absolute_net_activity_V3": "integrated_absolute_net_activity_V3",
        }
    )
    pivot["delta_integrated_net_flux_V3_minus_V1"] = (
        pivot["integrated_net_flux_V3"] - pivot["integrated_net_flux_V1"]
    )
    pivot["delta_integrated_absolute_activity_V3_minus_V1"] = (
        pivot["integrated_absolute_net_activity_V3"]
        - pivot["integrated_absolute_net_activity_V1"]
    )
    return pivot


def summarize_contrast(
    frame: pd.DataFrame,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(group_columns, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row["n_paired_fits"] = len(group)
        for column in value_columns:
            all_values = group[column].to_numpy(float)
            values = all_values[np.isfinite(all_values)]
            row[f"{column}_n_finite"] = len(values)
            if len(values) == 0:
                for suffix in (
                    "mean",
                    "std_ddof0",
                    "median",
                    "q25",
                    "q75",
                    "fraction_negative",
                    "fraction_positive",
                    "fraction_zero",
                    "majority_direction_fraction",
                ):
                    row[f"{column}_{suffix}"] = np.nan
                row[f"{column}_majority_direction"] = "undefined"
                row[f"{column}_majority_direction_count"] = 0
                row[f"{column}_direction_tied"] = False
                row[f"{column}_direction_unanimous"] = False
                continue
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std_ddof0"] = float(values.std(ddof=0))
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_q25"] = float(np.quantile(values, 0.25))
            row[f"{column}_q75"] = float(np.quantile(values, 0.75))
            consistency = direction_consistency(values)
            for metric in (
                "fraction_negative",
                "fraction_positive",
                "fraction_zero",
                "majority_direction",
                "majority_direction_fraction",
                "majority_direction_count",
                "direction_tied",
                "direction_unanimous",
            ):
                row[f"{column}_{metric}"] = consistency[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def build_condition_effects(frame: pd.DataFrame) -> pd.DataFrame:
    index = frame.set_index(["fit_id", "variant", "condition", "reaction_id"])
    rows: list[pd.DataFrame] = []
    for condition in CONDITIONS:
        if condition.name == "untreated":
            continue
        reference = (
            "hrg"
            if condition.with_hrg and condition.alk_activity < 1.0
            else "untreated"
        )
        condition_frame = index.xs(condition.name, level="condition")
        reference_frame = index.xs(reference, level="condition")
        if not condition_frame.index.equals(reference_frame.index):
            reference_frame = reference_frame.reindex(condition_frame.index)
        if (
            reference_frame[["integrated_net_flux", "integrated_absolute_net_activity"]]
            .isna()
            .any()
            .any()
        ):
            raise RuntimeError(
                f"Could not align {condition.name} with reference {reference}."
            )
        aligned_condition = condition_frame
        aligned_reference = reference_frame
        result = aligned_condition[
            ["integrated_net_flux", "integrated_absolute_net_activity"]
        ].copy()
        result["delta_integrated_net_flux"] = (
            aligned_condition["integrated_net_flux"]
            - aligned_reference["integrated_net_flux"]
        )
        result["delta_integrated_absolute_net_activity"] = (
            aligned_condition["integrated_absolute_net_activity"]
            - aligned_reference["integrated_absolute_net_activity"]
        )
        reference_activity = aligned_reference[
            "integrated_absolute_net_activity"
        ].to_numpy(float)
        activity_delta = result["delta_integrated_absolute_net_activity"].to_numpy(
            float
        )
        result["reference_integrated_absolute_net_activity"] = reference_activity
        result["relative_change_integrated_absolute_net_activity_percent"] = np.divide(
            100.0 * activity_delta,
            reference_activity,
            out=np.full_like(reference_activity, np.nan),
            where=reference_activity > INTEGRATED_ZERO_TOLERANCE,
        )
        result = result.reset_index()
        result["condition"] = condition.name
        result["reference_condition"] = reference
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def build_pathway_activity(
    frame: pd.DataFrame, catalog: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = frame.merge(
        catalog[["reaction_id", "organizational_group"]],
        on="reaction_id",
        how="left",
        validate="many_to_one",
    )
    keys = [
        "fit_id",
        "variant",
        "condition",
        "with_hrg",
        "alk_activity",
        "organizational_group",
    ]
    by_fit = (
        joined.assign(absolute_integrated_net_flux=joined["integrated_net_flux"].abs())
        .groupby(keys, sort=False, as_index=False)
        .agg(
            n_reactions=("reaction_id", "nunique"),
            sum_integrated_absolute_net_activity=(
                "integrated_absolute_net_activity",
                "sum",
            ),
            sum_absolute_integrated_net_flux=("absolute_integrated_net_flux", "sum"),
            algebraic_sum_integrated_net_flux=("integrated_net_flux", "sum"),
        )
    )
    summary = summarize_contrast(
        by_fit,
        ["variant", "condition", "with_hrg", "alk_activity", "organizational_group"],
        [
            "sum_integrated_absolute_net_activity",
            "sum_absolute_integrated_net_flux",
            "algebraic_sum_integrated_net_flux",
        ],
    ).rename(columns={"n_paired_fits": "n_fits"})
    return by_fit, summary


def build_sankey_candidates(
    summary: pd.DataFrame, catalog: pd.DataFrame
) -> pd.DataFrame:
    candidates = summary.merge(
        catalog[
            [
                "reaction_id",
                "organizational_group",
                "nominal_ode_equation",
                "stoichiometric_changes",
                "rate_law",
            ]
        ],
        on="reaction_id",
        how="left",
        validate="many_to_one",
    )
    direction_columns = [
        "fraction_fits_net_negative",
        "fraction_fits_net_positive",
        "fraction_fits_net_zero",
    ]
    direction_fractions = candidates[direction_columns].to_numpy(float)
    maximum = direction_fractions.max(axis=1)
    tied = (direction_fractions == maximum[:, None]).sum(axis=1) > 1
    direction_labels = np.array(["negative", "positive", "zero"], dtype=object)
    majority = direction_labels[np.argmax(direction_fractions, axis=1)]
    candidates["majority_integrated_net_direction"] = np.where(
        tied, "ambiguous", majority
    )
    candidates["fraction_fits_supporting_majority_direction"] = maximum
    candidates["n_fits_supporting_majority_direction"] = np.rint(
        maximum * candidates["n_fits"].to_numpy(int)
    ).astype(int)
    candidates["direction_tied"] = tied
    candidates["direction_unanimous"] = maximum == 1.0

    width = candidates["integrated_absolute_net_activity_median"]
    totals = candidates.groupby(["variant", "condition"], sort=False)[
        "integrated_absolute_net_activity_median"
    ].transform("sum")
    candidates["candidate_width_median_integrated_absolute_net_activity"] = width
    candidates["candidate_width_q25_integrated_absolute_net_activity"] = candidates[
        "integrated_absolute_net_activity_q25"
    ]
    candidates["candidate_width_q75_integrated_absolute_net_activity"] = candidates[
        "integrated_absolute_net_activity_q75"
    ]
    candidates["candidate_width_iqr_integrated_absolute_net_activity"] = (
        candidates["integrated_absolute_net_activity_q75"]
        - candidates["integrated_absolute_net_activity_q25"]
    )
    candidates["candidate_width_share_sum_of_reaction_medians"] = np.divide(
        width,
        totals,
        out=np.zeros(len(candidates), dtype=float),
        where=totals.to_numpy(float) > 0,
    )
    columns = [
        "variant",
        "condition",
        "reaction_id",
        "organizational_group",
        "nominal_ode_equation",
        "stoichiometric_changes",
        "rate_law",
        "candidate_width_median_integrated_absolute_net_activity",
        "candidate_width_q25_integrated_absolute_net_activity",
        "candidate_width_q75_integrated_absolute_net_activity",
        "candidate_width_iqr_integrated_absolute_net_activity",
        "candidate_width_share_sum_of_reaction_medians",
        "integrated_absolute_net_activity_mean",
        "integrated_absolute_net_activity_std_ddof0",
        "integrated_absolute_net_activity_median",
        "integrated_net_flux_mean",
        "integrated_net_flux_median",
        "majority_integrated_net_direction",
        "fraction_fits_supporting_majority_direction",
        "n_fits_supporting_majority_direction",
        "direction_tied",
        "direction_unanimous",
        "fraction_fits_net_negative",
        "fraction_fits_net_positive",
        "fraction_fits_net_zero",
        "fraction_fits_sign_reversing",
        "mean_fraction_time_positive",
        "mean_fraction_time_negative",
        "mean_fraction_time_near_zero",
    ]
    return candidates[columns].sort_values(
        [
            "variant",
            "condition",
            "candidate_width_median_integrated_absolute_net_activity",
        ],
        ascending=[True, True, False],
        kind="stable",
    )


def plot_selected_reactions(
    integrated: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    paired_summary: pd.DataFrame,
    catalog: pd.DataFrame,
    output_dir: Path,
) -> None:
    names = catalog.set_index("reaction_id")["nominal_ode_equation"].to_dict()
    condition_names = [condition.name for condition in CONDITIONS]
    condition_labels = [condition.label for condition in CONDITIONS]
    x = np.arange(len(CONDITIONS), dtype=float)
    offsets = {"V1": -0.10, "V3": 0.10}
    colors = {"V1": "#377eb8", "V3": "#e41a1c"}

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for reaction_id, ax in zip(SELECTED_REACTIONS, axes.flat):
        subset = summary[summary["reaction_id"] == reaction_id]
        for variant in VARIANTS:
            indexed = subset[subset["variant"] == variant].set_index("condition")
            median = indexed.loc[
                condition_names, "integrated_absolute_net_activity_median"
            ].to_numpy(float)
            q25 = indexed.loc[
                condition_names, "integrated_absolute_net_activity_q25"
            ].to_numpy(float)
            q75 = indexed.loc[
                condition_names, "integrated_absolute_net_activity_q75"
            ].to_numpy(float)
            raw = integrated[
                (integrated["reaction_id"] == reaction_id)
                & (integrated["variant"] == variant)
            ]
            for condition_index, condition_name in enumerate(condition_names):
                points = raw.loc[
                    raw["condition"] == condition_name,
                    "integrated_absolute_net_activity",
                ].to_numpy(float)
                jitter = np.linspace(-0.035, 0.035, len(points))
                ax.scatter(
                    condition_index + offsets[variant] + jitter,
                    points,
                    s=9,
                    alpha=0.28,
                    color=colors[variant],
                    linewidths=0,
                )
            ax.errorbar(
                x + offsets[variant],
                median,
                yerr=np.vstack((median - q25, q75 - median)),
                marker="D",
                linestyle="none",
                capsize=3,
                color=colors[variant],
                label=f"{variant} median/IQR",
                zorder=3,
            )
        ax.set_title(f"R{reaction_id}: {names[reaction_id]}", fontsize=9)
        ax.set_ylabel("Integrated |net rate|")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, condition_labels, rotation=35, ha="right", fontsize=8)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        "Selected implemented reactions: individual fits and median/IQR activity"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"selected_reaction_absolute_activity.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    for ax in axes.flat:
        ax.set_yscale("log")
    fig.suptitle(
        "Selected implemented reactions: individual fits and median/IQR activity "
        "(log scale)"
    )
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"selected_reaction_absolute_activity_log.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)

    value = "delta_integrated_absolute_activity_V3_minus_V1"
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for reaction_id, ax in zip(SELECTED_REACTIONS, axes.flat):
        indexed = paired_summary[
            paired_summary["reaction_id"] == reaction_id
        ].set_index("condition")
        median = indexed.loc[condition_names, f"{value}_median"].to_numpy(float)
        q25 = indexed.loc[condition_names, f"{value}_q25"].to_numpy(float)
        q75 = indexed.loc[condition_names, f"{value}_q75"].to_numpy(float)
        raw = paired[paired["reaction_id"] == reaction_id]
        for condition_index, condition_name in enumerate(condition_names):
            points = raw.loc[raw["condition"] == condition_name, value].to_numpy(float)
            jitter = np.linspace(-0.055, 0.055, len(points))
            ax.scatter(
                condition_index + jitter,
                points,
                s=9,
                alpha=0.28,
                linewidths=0,
            )
        ax.errorbar(
            x,
            median,
            yerr=np.vstack((median - q25, q75 - median)),
            marker="D",
            linestyle="none",
            capsize=3,
            color="black",
            zorder=3,
        )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"R{reaction_id}: {names[reaction_id]}", fontsize=9)
        ax.set_ylabel("V3 − V1 activity")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, condition_labels, rotation=35, ha="right", fontsize=8)
    fig.suptitle("Paired V3 − V1 activity: individual fits and median/IQR difference")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"selected_reaction_paired_activity_difference.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_matched_activity_changes(
    condition_effects: pd.DataFrame,
    condition_effect_summary: pd.DataFrame,
    catalog: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot paired relative responses with their exact fit-level distributions."""

    names = catalog.set_index("reaction_id")["nominal_ode_equation"].to_dict()
    plotted_conditions = [
        condition for condition in CONDITIONS if condition.name != "untreated"
    ]
    condition_names = [condition.name for condition in plotted_conditions]
    condition_labels = [condition.label for condition in plotted_conditions]
    x = np.arange(len(plotted_conditions), dtype=float)
    offsets = {"V1": -0.10, "V3": 0.10}
    colors = {"V1": "#377eb8", "V3": "#e41a1c"}
    value = "relative_change_integrated_absolute_net_activity_percent"

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for reaction_id, ax in zip(SELECTED_REACTIONS, axes.flat):
        subset = condition_effect_summary[
            condition_effect_summary["reaction_id"] == reaction_id
        ]
        raw = condition_effects[condition_effects["reaction_id"] == reaction_id]
        for variant in VARIANTS:
            indexed = subset[subset["variant"] == variant].set_index("condition")
            median = indexed.loc[condition_names, f"{value}_median"].to_numpy(float)
            q25 = indexed.loc[condition_names, f"{value}_q25"].to_numpy(float)
            q75 = indexed.loc[condition_names, f"{value}_q75"].to_numpy(float)
            raw_variant = raw[raw["variant"] == variant]
            for condition_index, condition_name in enumerate(condition_names):
                points = (
                    raw_variant.loc[raw_variant["condition"] == condition_name, value]
                    .dropna()
                    .to_numpy(float)
                )
                jitter = np.linspace(-0.035, 0.035, len(points))
                ax.scatter(
                    condition_index + offsets[variant] + jitter,
                    points,
                    s=9,
                    alpha=0.28,
                    color=colors[variant],
                    linewidths=0,
                )
            ax.errorbar(
                x + offsets[variant],
                median,
                yerr=np.vstack((median - q25, q75 - median)),
                marker="D",
                linestyle="none",
                capsize=3,
                color=colors[variant],
                label=f"{variant} median/IQR",
                zorder=3,
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(f"R{reaction_id}: {names[reaction_id]}", fontsize=9)
        ax.set_ylabel("Matched activity change (%)")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1]:
        ax.set_xticks(x, condition_labels, rotation=35, ha="right", fontsize=8)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        "Matched-background reaction responses: individual fits and median/IQR"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"selected_reaction_matched_relative_change.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.reuse_fit_level and args.max_fits is not None:
        raise ValueError("--reuse-fit-level cannot be combined with --max-fits.")
    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (
        REACTION_FLUX_OUTPUT
        if not limited_run
        else REACTION_FLUX_OUTPUT.parent / f"reaction_flux_smoke_{args.max_fits}_fits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_reaction_catalog()
    reaction_ids = tuple(int(value) for value in catalog["reaction_id"])
    if args.reuse_fit_level:
        fit_level_path = output_dir / "integrated_reaction_flux_by_fit.csv.gz"
        if not fit_level_path.is_file():
            raise FileNotFoundError(
                f"Missing {fit_level_path}. Run Step 3 once without --reuse-fit-level."
            )
        integrated = pd.read_csv(fit_level_path)
        required_contexts = len(VARIANTS) * len(CONDITIONS) * len(reaction_ids)
        counts = integrated.groupby("fit_id", sort=False).size()
        if (
            integrated["fit_id"].nunique() != EXPECTED_FITS
            or not (counts == required_contexts).all()
        ):
            raise RuntimeError(
                "Reuse mode requires the complete 42-fit integrated-flux table."
            )
        print(
            "Step 3 robust-summary rebuild: using the existing complete "
            "42-fit integrated-flux table; no ODE solves will run.",
            flush=True,
        )
        diagnostics = None
        time_summary = None
        paired_time_summary = None
        fits = []
    else:
        equation_class, C, V = load_model_equation()
        fits = load_accepted_fits(args.max_fits)
        if not limited_run and len(fits) != EXPECTED_FITS:
            raise RuntimeError("A full scientific run requires all 42 accepted fits.")
        print(
            f"Step 3: {len(fits)} fits × {len(VARIANTS)} variants × "
            f"{len(CONDITIONS)} conditions × {len(reaction_ids)} reactions.",
            flush=True,
        )
        integrated, diagnostics, time_mean, time_std, paired_mean, paired_std = (
            simulate_flux_ensemble(fits, equation_class, C, V, reaction_ids)
        )
        time_summary = build_time_summary(time_mean, time_std, reaction_ids, len(fits))
        paired_time_summary = build_paired_time_summary(
            paired_mean, paired_std, reaction_ids, len(fits)
        )

    integrated_summary = summarize_integrated_flux(integrated)
    paired = build_paired_integrated_table(integrated)
    paired_summary = summarize_contrast(
        paired,
        ["condition", "with_hrg", "alk_activity", "reaction_id"],
        [
            "delta_integrated_net_flux_V3_minus_V1",
            "delta_integrated_absolute_activity_V3_minus_V1",
        ],
    )
    condition_effects = build_condition_effects(integrated)
    condition_effect_summary = summarize_contrast(
        condition_effects,
        ["variant", "condition", "reference_condition", "reaction_id"],
        [
            "delta_integrated_net_flux",
            "delta_integrated_absolute_net_activity",
            "relative_change_integrated_absolute_net_activity_percent",
        ],
    )
    pathway_by_fit, pathway_summary = build_pathway_activity(integrated, catalog)
    sankey_candidates = build_sankey_candidates(integrated_summary, catalog)
    sign_diagnostics = integrated[
        [
            "fit_id",
            "variant",
            "condition",
            "reaction_id",
            "integrated_net_direction",
            "sign_reversing",
            "fraction_time_positive",
            "fraction_time_negative",
            "fraction_time_near_zero",
        ]
    ]

    if not args.reuse_fit_level:
        integrated.to_csv(
            output_dir / "integrated_reaction_flux_by_fit.csv.gz",
            index=False,
            compression="gzip",
        )
    integrated_summary.to_csv(
        output_dir / "integrated_reaction_flux_summary.csv", index=False
    )
    if time_summary is not None:
        time_summary.to_csv(
            output_dir / "reaction_flux_time_summary.csv.gz",
            index=False,
            compression="gzip",
        )
    paired.to_csv(output_dir / "paired_v3_minus_v1_integrated_flux.csv", index=False)
    paired_summary.to_csv(
        output_dir / "paired_v3_minus_v1_integrated_flux_summary.csv", index=False
    )
    if paired_time_summary is not None:
        paired_time_summary.to_csv(
            output_dir / "paired_v3_minus_v1_flux_time_summary.csv.gz",
            index=False,
            compression="gzip",
        )
    condition_effects.to_csv(
        output_dir / "matched_background_flux_changes_by_fit.csv", index=False
    )
    condition_effect_summary.to_csv(
        output_dir / "matched_background_flux_changes_summary.csv", index=False
    )
    sign_diagnostics.to_csv(
        output_dir / "reaction_sign_diagnostics.csv.gz",
        index=False,
        compression="gzip",
    )
    pathway_by_fit.to_csv(output_dir / "pathway_group_activity_by_fit.csv", index=False)
    pathway_summary.to_csv(
        output_dir / "pathway_group_activity_summary.csv", index=False
    )
    sankey_candidates.to_csv(
        output_dir / "sankey_flux_width_candidates.csv", index=False
    )
    if diagnostics is not None:
        diagnostics.to_csv(output_dir / "solver_diagnostics.csv", index=False)

    plot_selected_reactions(
        integrated, integrated_summary, paired, paired_summary, catalog, output_dir
    )
    plot_matched_activity_changes(
        condition_effects, condition_effect_summary, catalog, output_dir
    )

    print(f"Step 3 outputs written to: {output_dir}")
    if args.reuse_fit_level:
        print(
            "Robust summaries rebuilt from existing fits; no ODE solves were repeated."
        )
    elif limited_run:
        print("This limited-fit run is for development only; rerun without --max-fits.")
    else:
        print("Full 42-fit reaction-flux analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

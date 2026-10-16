"""Constraint-preserving central sensitivity analysis for fitted free values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def central_log_sensitivity(
    viability_minus: float,
    viability_plus: float,
    relative_step: float,
) -> float:
    """Return a centered derivative of log viability with respect to log value."""

    if not 0 < relative_step < 1:
        raise ValueError("relative_step must lie between 0 and 1.")
    if not (np.isfinite(viability_minus) and np.isfinite(viability_plus)):
        return float("nan")
    if viability_minus <= 0 or viability_plus <= 0:
        return float("nan")
    denominator = 2.0 * np.log1p(relative_step)
    return float((np.log(viability_plus) - np.log(viability_minus)) / denominator)


def summarize_sensitivity(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate signed and absolute sensitivities across accepted fits."""

    grouping = ["model", "variant", "target_type", "target_name"]
    required = set(grouping + ["fit_id", "sensitivity"])
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Sensitivity table is missing columns: {sorted(missing)}")
    summary = (
        raw.groupby(grouping, as_index=False, sort=False)
        .agg(
            n_fits=("fit_id", "nunique"),
            mean_sensitivity=("sensitivity", "mean"),
            median_sensitivity=("sensitivity", "median"),
            standard_deviation=("sensitivity", "std"),
            mean_absolute_sensitivity=("sensitivity", lambda x: np.nanmean(np.abs(x))),
            median_absolute_sensitivity=("sensitivity", lambda x: np.nanmedian(np.abs(x))),
        )
        .sort_values(
            ["model", "variant", "mean_absolute_sensitivity", "target_type", "target_name"],
            ascending=[True, True, False, True, True],
        )
        .reset_index(drop=True)
    )
    return summary


def write_sensitivity_tables(raw: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Write per-fit sensitivities and their summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "sensitivity.csv"
    summary_path = output_dir / "sensitivity_summary.csv"
    raw.to_csv(raw_path, index=False)
    summarize_sensitivity(raw).to_csv(summary_path, index=False)
    return raw_path, summary_path


def simulate_sensitivity(
    *,
    engine: object,
    fits: list[object],
    variants: tuple[str, ...],
    relative_step: float,
) -> pd.DataFrame:
    """Perturb fitted free values while preserving sharing and variant rules.

    Perturbations are applied to the saved, pre-variant arrays. The model then
    reapplies dependent-parameter constraints and variant context before every
    solve, keeping shared parameters and variant-specific initial conditions
    consistent.
    """

    if not 0 < relative_step < 1:
        raise ValueError("relative_step must lie between 0 and 1.")
    plus_factor = 1.0 + relative_step
    minus_factor = 1.0 / plus_factor
    rows: list[dict[str, object]] = []
    for fit in fits:
        engine.validate_fit(fit)
        for variant in variants:
            base_solution = engine.solve_context(
                fit.parameters,
                fit.initial_values,
                variant=variant,
                with_hrg=False,
            )
            base_summary = engine.summarize_signals(base_solution)
            targets = [
                ("model_parameter", name) for name in fit.estimated_parameter_names
            ] + [
                ("initial_concentration", name) for name in fit.estimated_initial_names
            ]
            for target_type, target_name in targets:
                minus_parameters = np.asarray(fit.parameters, dtype=float).copy()
                plus_parameters = np.asarray(fit.parameters, dtype=float).copy()
                minus_initials = np.asarray(fit.initial_values, dtype=float).copy()
                plus_initials = np.asarray(fit.initial_values, dtype=float).copy()
                if target_type == "model_parameter":
                    index = engine.model.parameter_index(target_name)
                    base_value = float(fit.parameters[index])
                    minus_parameters[index] *= minus_factor
                    plus_parameters[index] *= plus_factor
                else:
                    index = engine.model.species_index(target_name)
                    base_value = float(fit.initial_values[index])
                    minus_initials[index] *= minus_factor
                    plus_initials[index] *= plus_factor
                minus_solution = engine.solve_context(
                    minus_parameters,
                    minus_initials,
                    variant=variant,
                    with_hrg=False,
                )
                plus_solution = engine.solve_context(
                    plus_parameters,
                    plus_initials,
                    variant=variant,
                    with_hrg=False,
                )
                viability_minus = engine.viability_from_summaries(
                    engine.summarize_signals(minus_solution),
                    base_summary,
                    intercept=fit.viability_intercept,
                    akt_coefficient=fit.akt_coefficient,
                    erk_coefficient=fit.erk_coefficient,
                )
                viability_plus = engine.viability_from_summaries(
                    engine.summarize_signals(plus_solution),
                    base_summary,
                    intercept=fit.viability_intercept,
                    akt_coefficient=fit.akt_coefficient,
                    erk_coefficient=fit.erk_coefficient,
                )
                rows.append(
                    {
                        "model": fit.model,
                        "fit_id": fit.fit_id,
                        "seed": fit.seed,
                        "variant": variant,
                        "target_type": target_type,
                        "target_name": target_name,
                        "base_value": base_value,
                        "minus_factor": minus_factor,
                        "plus_factor": plus_factor,
                        "viability_minus": viability_minus,
                        "viability_plus": viability_plus,
                        "sensitivity": central_log_sensitivity(
                            viability_minus, viability_plus, relative_step
                        ),
                    }
                )
    return pd.DataFrame(rows)

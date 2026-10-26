#!/usr/bin/env python3
"""Calculate reaction activities for untreated and 80% ALK inhibition maps.

The source-defined net rate laws and trapezoidal integral of their absolute
values retain the original numerical definitions. This stage writes source
activities and solver diagnostics; the differential map stage makes the two
publication figures and paired summaries.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .model_access import EXPECTED_FITS, N_REACTIONS
from .paths import (
    DYNAMICS_TOLERANCE, MODEL_DICTIONARY_OUTPUT, REACTION_FLUX_OUTPUT,
    ensure_output_directories,
)
from .run_baseline_ensemble import (
    CONDITIONS, NEGATIVE_STATE_TOLERANCE, TIME_SECONDS, VARIANTS,
    AcceptedFit, apply_context, load_accepted_fits, load_model_equation,
)

RATE_ZERO_TOLERANCE = 1e-12
INTEGRATED_ZERO_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-fits", type=int, default=None,
                        help="Development-only limit; writes to a separate folder.")
    parser.add_argument("--reuse-fit-level", action="store_true",
                        help="Validate and reuse saved activities without ODE solves.")
    return parser.parse_args()


def load_reaction_catalog() -> pd.DataFrame:
    path = MODEL_DICTIONARY_OUTPUT / "reaction_catalog.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the dictionary stage first."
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



def simulate_flux_ensemble(
    fits: list[AcceptedFit],
    equation_class: Any,
    C: Any,
    V: Any,
    reaction_ids: tuple[int, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the original rate laws for the two adopted conditions."""

    n_fits = len(fits)
    n_variants = len(VARIANTS)
    n_conditions = len(CONDITIONS)
    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    equation = equation_class(perturbation={})
    completed = 0
    total = n_fits * n_variants * n_conditions

    for fit in fits:
        for variant in VARIANTS:
            for condition in CONDITIONS:
                flux, diagnostics = solve_and_evaluate_flux(
                    fit,
                    variant,
                    condition,
                    equation,
                    C,
                    V,
                    reaction_ids,
                )
                metrics = flux_metrics(flux)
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

    return pd.DataFrame(metric_rows), pd.DataFrame(diagnostic_rows)



def validate_saved_activities(frame: pd.DataFrame, reaction_ids: tuple[int, ...]) -> pd.DataFrame:
    """Select the adopted contexts and reject missing, duplicated or wrong fits."""
    required = {"fit_id", "variant", "condition", "reaction_id", "integrated_absolute_net_activity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Saved reaction activities lack columns: {sorted(missing)}")
    selected = frame.loc[frame.condition.isin(c.name for c in CONDITIONS)].copy()
    keys = ["fit_id", "variant", "condition", "reaction_id"]
    if selected.duplicated(keys).any():
        raise ValueError("Duplicate saved reaction activities.")
    expected = pd.MultiIndex.from_product(
        [[f.fit_id for f in load_accepted_fits(None)], VARIANTS,
         [c.name for c in CONDITIONS], reaction_ids], names=keys,
    )
    observed = pd.MultiIndex.from_frame(selected[keys])
    if len(observed) != len(expected) or len(expected.difference(observed)):
        raise ValueError("Saved reaction activities do not cover the complete supplied Hill ensemble.")
    values = selected.integrated_absolute_net_activity.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Saved reaction activities must be finite and nonnegative.")
    return selected


def main() -> int:
    args = parse_args()
    if args.reuse_fit_level and args.max_fits is not None:
        raise ValueError("--reuse-fit-level cannot be combined with --max-fits.")
    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (REACTION_FLUX_OUTPUT if not limited_run else
                  REACTION_FLUX_OUTPUT.parent / f"reaction_flux_smoke_{args.max_fits}_fits")
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_reaction_catalog()
    reaction_ids = tuple(int(value) for value in catalog["reaction_id"])
    source = output_dir / "integrated_reaction_flux_by_fit.csv.gz"
    if args.reuse_fit_level:
        if not source.is_file():
            raise FileNotFoundError(f"Missing {source}. Run the activity stage first.")
        integrated = validate_saved_activities(pd.read_csv(source), reaction_ids)
        diagnostics = None
    else:
        equation_class, C, V = load_model_equation()
        fits = load_accepted_fits(args.max_fits)
        if not limited_run and len(fits) != EXPECTED_FITS:
            raise RuntimeError("A full scientific run requires all supplied accepted Hill fits.")
        print(f"Reaction activity: {len(fits)} fits × {len(VARIANTS)} variants × "
              f"{len(CONDITIONS)} conditions × {len(reaction_ids)} reactions.", flush=True)
        integrated, diagnostics = simulate_flux_ensemble(fits, equation_class, C, V, reaction_ids)
    integrated.to_csv(source, index=False, compression="gzip")
    if diagnostics is not None:
        diagnostics.to_csv(output_dir / "solver_diagnostics.csv", index=False)
    print(f"Reaction activities written to: {output_dir}")
    if args.reuse_fit_level:
        print("Validated saved activities; no ODE solves were repeated.")
    if limited_run:
        print("Development run only; rerun without --max-fits for publication.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

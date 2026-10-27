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

from ..results import FitResult
from .model_access import REACTION_IDS, reference_fits
from .paths import DYNAMICS_TOLERANCE, MODEL_NAME, REACTION_FLUX_OUTPUT
from .run_baseline_ensemble import (
    CONDITIONS, NEGATIVE_STATE_TOLERANCE, TIME_SECONDS, VARIANTS,
    apply_context, load_model_equation,
)

def solve_and_evaluate_flux(
    fit: FitResult,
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


def integrated_activity(flux: np.ndarray) -> np.ndarray:
    """Integrate |net rate| on the original one-second time grid."""
    return np.trapezoid(np.abs(flux), TIME_SECONDS, axis=1)


def simulate_flux_ensemble(
    fits: tuple[FitResult, ...],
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
                activities = integrated_activity(flux)
                for reaction_index, reaction_id in enumerate(reaction_ids):
                    metric_rows.append(
                        {
                            "fit_id": fit.fit_id,
                            "variant": variant,
                            "condition": condition.name,
                            "reaction_id": reaction_id,
                            "integrated_absolute_net_activity": activities[reaction_index],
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


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    REACTION_FLUX_OUTPUT.mkdir(parents=True, exist_ok=True)
    equation_class, C, V = load_model_equation()
    fits = reference_fits()
    print(f"Reaction activity [{MODEL_NAME}]: {len(fits)} fits × {len(VARIANTS)} variants × "
          f"{len(CONDITIONS)} conditions × {len(REACTION_IDS)} reactions.", flush=True)
    integrated, diagnostics = simulate_flux_ensemble(fits, equation_class, C, V, REACTION_IDS)
    integrated.to_csv(REACTION_FLUX_OUTPUT / "integrated_reaction_flux_by_fit.csv.gz",
                      index=False, compression="gzip")
    diagnostics.to_csv(REACTION_FLUX_OUTPUT / "solver_diagnostics.csv", index=False)
    print(f"Reaction activities written to: {REACTION_FLUX_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

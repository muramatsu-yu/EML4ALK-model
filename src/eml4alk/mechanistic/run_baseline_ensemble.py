"""Shared fitted-ensemble inputs for the reaction-activity calculation.

The model, context application, fit arrays and one-second time grid retain
exactly the definitions used by the original reaction-flux analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .model_access import model, reference_fits

VARIANTS = ("V1", "V3")
TIME_SECONDS = np.arange(0.0, 1801.0, 1.0)
NEGATIVE_STATE_TOLERANCE = -1e-6

@dataclass(frozen=True)
class Condition:
    """One baseline signalling context represented by the current model."""

    name: str
    label: str
    with_hrg: bool
    alk_activity: float
    color: str
    linestyle: str



CONDITIONS = (
    Condition("untreated", "Untreated", False, 1.0, "#4d4d4d", "-"),
    Condition("alk_inhibition_80", "ALK inhibition 80%", False, 0.2, "#08519c", "-"),
)


@dataclass(frozen=True)
class AcceptedFit:
    """Arrays required for one accepted ensemble member."""

    fit_id: str
    parameters: np.ndarray
    initial_values: np.ndarray
    b_pakt: float
    c_perk: float
    inhibitors: dict[str, float]



def load_model_equation() -> tuple[Any, Any, Any]:
    """Load the shared Hill equation and named species/parameter catalogues."""

    adapter = model()
    return adapter.module.DifferentialEquation, adapter.module.C, adapter.module.V



def load_accepted_fits(max_fits: int | None) -> list[AcceptedFit]:
    """Load validated upstream NPZ fits without converting species indices."""
    fits = reference_fits()
    if max_fits is not None:
        if not 1 <= max_fits <= len(fits):
            raise ValueError(f"--max-fits must be in 1..{len(fits)}")
        fits = fits[:max_fits]
    return [
        AcceptedFit(
            fit_id=f.fit_id,
            parameters=f.parameters.copy(),
            initial_values=f.initial_values.copy(),
            b_pakt=f.akt_coefficient / f.viability_intercept,
            c_perk=f.erk_coefficient / f.viability_intercept,
            inhibitors=f.inhibitor_constants,
        )
        for f in fits
    ]



def apply_context(parameters, initial_values, variant, condition, C, V):
    """Use the shared engine's variant and virtual-intervention definitions."""
    from ..perturbations import parameter_activity_map

    adapter = model()
    x, y0 = adapter.apply_variant(
        parameters, initial_values, variant, with_hrg=condition.with_hrg
    )
    activities, _ = parameter_activity_map(adapter, {"pALK": condition.alk_activity})
    for index, activity in activities.items():
        x[index] *= activity
    return x, y0

"""Shared fitted-ensemble inputs for the reaction-activity calculation.

The model, context application, fit arrays and one-second time grid retain
exactly the definitions used by the original reaction-flux analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .model_access import model

VARIANTS = ("V1", "V3")
TIME_SECONDS = np.arange(0.0, 1801.0, 1.0)
NEGATIVE_STATE_TOLERANCE = -1e-6


@dataclass(frozen=True)
class Condition:
    """One baseline signalling context represented by the current model."""

    name: str
    with_hrg: bool
    alk_activity: float


CONDITIONS = (
    Condition("untreated", False, 1.0),
    Condition("alk_inhibition_80", False, 0.2),
)


def load_model_equation() -> tuple[Any, Any, Any]:
    """Load the selected model equation and named species/parameter catalogues."""

    adapter = model()
    return adapter.module.DifferentialEquation, adapter.module.C, adapter.module.V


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

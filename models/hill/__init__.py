"""Hill-type EML4-ALK signalling model."""

from .name2idx import C, V
from .ode import DifferentialEquation, initial_values, param_values
from .reaction_network import ReactionNetwork
from .search_param import (
    ESTIMATED_INITIAL_NAMES,
    ESTIMATED_PARAMETER_NAMES,
    SHARED_PARAMETERS,
    VARIANT_ZERO_PARAMETERS,
    SearchParam,
    apply_constraints,
)

MODEL_NAME = "hill"

__all__ = [
    "C",
    "V",
    "DifferentialEquation",
    "ReactionNetwork",
    "SearchParam",
    "ESTIMATED_INITIAL_NAMES",
    "ESTIMATED_PARAMETER_NAMES",
    "SHARED_PARAMETERS",
    "VARIANT_ZERO_PARAMETERS",
    "apply_constraints",
    "initial_values",
    "param_values",
]

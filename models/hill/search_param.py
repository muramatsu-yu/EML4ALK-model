"""Independent fitted values and constraints for the Hill model."""

from __future__ import annotations

import numpy as np

from .name2idx import C, V
from .ode import initial_values, param_values


ESTIMATED_PARAMETER_NAMES = (
    "kf1", "kr1", "kf2", "kr2", "kf3", "K_COND_V1", "K_COND_V3",
    "kf4", "kf5", "kf6", "kf7", "kf8", "kf10", "kr10", "kf12",
    "kf15", "kf19", "kr19", "k20_V1", "k20_V3", "kf21", "kf22",
    "k23_V1", "k23_V3", "kf24", "kf25", "kf27", "V29", "K29",
    "V30", "K30", "V32", "K32", "V34", "K34", "V35", "K35",
    "V36", "K36", "V37", "K37", "V38", "K38", "V39", "K39",
    "V40", "K40", "V42", "K42", "V43", "K43", "V44", "K44",
    "V45", "K45", "kf47", "kf49",
)
ESTIMATED_INITIAL_NAMES = (
    "GF1", "ErbB1", "PI3K", "Shc", "GS", "GF2", "ErbB2_3",
    "ALK", "Ras_GDP", "Raf", "MEK", "ERK", "PI", "AKT",
    "HRG", "V3_ErbB",
)
SHARED_PARAMETERS = {
    "kf11": "kf2",
    "kr11": "kr2",
    "kf13": "kf4",
    "kf14": "kf5",
    "kr14": "kr5",
    "kf16": "kf7",
    "kf48": "kf47",
}
VARIANT_ZERO_PARAMETERS = {
    "V1": ("K_COND_V3", "n_COND_V3", "k20_V3", "k23_V3"),
    "V3": ("K_COND_V1", "n_COND_V1", "k20_V1", "k23_V1"),
}


def apply_constraints(parameters: np.ndarray) -> np.ndarray:
    """Return a copy with all fitted sharing constraints re-applied."""

    constrained = np.asarray(parameters, dtype=float).copy()
    if constrained.shape != (C.NUM,):
        raise ValueError(f"Expected {C.NUM} Hill parameters, got {constrained.shape}.")
    for dependent, source in SHARED_PARAMETERS.items():
        constrained[getattr(C, dependent)] = constrained[getattr(C, source)]
    return constrained


class SearchParam:
    """Independent fitted parameter and initial-value indices."""

    def __init__(self) -> None:
        self.idx_params = [getattr(C, name) for name in ESTIMATED_PARAMETER_NAMES]
        self.idx_initials = [getattr(V, name) for name in ESTIMATED_INITIAL_NAMES]

    def free_defaults(self) -> np.ndarray:
        parameters = np.asarray(param_values(), dtype=float)
        initials = np.asarray(initial_values(), dtype=float)
        return np.concatenate((parameters[self.idx_params], initials[self.idx_initials]))

    def get_region(self, log10_half_width: float = 1.0) -> np.ndarray:
        """Return log10 bounds around the default free values."""

        values = self.free_defaults()
        if np.any(values <= 0):
            raise ValueError("All independent defaults must be positive for log estimation.")
        center = np.log10(values)
        return np.vstack((center - log10_half_width, center + log10_half_width))

    def update(self, individual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(individual, dtype=float)
        expected = len(self.idx_params) + len(self.idx_initials)
        if values.shape != (expected,):
            raise ValueError(f"Expected {expected} independent values, got {values.shape}.")
        parameters = np.asarray(param_values(), dtype=float)
        initials = np.asarray(initial_values(), dtype=float)
        parameters[self.idx_params] = values[: len(self.idx_params)]
        initials[self.idx_initials] = values[len(self.idx_params) :]
        return apply_constraints(parameters), initials

"""Reuse the shared model and named reference-fit validation."""

from functools import lru_cache
import numpy as np
from ..simulation import ModelAdapter
from ..results import load_accepted_fits
from .paths import REFERENCE_FITS, CONFIG, MODEL_NAME

EXPECTED_FITS = {"hill": 42, "mass_action": 43}[MODEL_NAME]


@lru_cache(maxsize=1)
def model():
    return ModelAdapter.load(MODEL_NAME)


@lru_cache(maxsize=1)
def reference_fits():
    adapter = model()
    fits = load_accepted_fits(
        REFERENCE_FITS,
        expected_model=MODEL_NAME,
        expected_threshold=CONFIG["estimation"]["rmse_threshold"],
    )
    if len(fits) != EXPECTED_FITS:
        raise ValueError(
            f"Reaction activities require the supplied {EXPECTED_FITS} {MODEL_NAME} fits."
        )
    for fit in fits:
        if (
            fit.parameter_names != adapter.parameter_names
            or fit.species_names != adapter.species_names
        ):
            raise ValueError(f"Named model catalogues do not match {fit.fit_id}.")
        if (
            fit.estimated_parameter_names != adapter.estimated_parameter_names
            or fit.estimated_initial_names != adapter.estimated_initial_names
        ):
            raise ValueError(
                f"Estimated-variable catalogues do not match {fit.fit_id}."
            )
        np.testing.assert_array_equal(
            adapter.apply_constraints(fit.parameters), fit.parameters
        )
    return tuple(fits)


FIT_IDS = tuple(fit.fit_id for fit in reference_fits())
REACTION_IDS = tuple(
    sorted(
        model().equation.flux(
            0, model().default_initial_values(), model().default_parameters()
        )
    )
)

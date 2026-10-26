"""Reuse the shared model and named reference-fit validation."""

from functools import lru_cache
import numpy as np
from ..simulation import ModelAdapter
from ..results import load_accepted_fits
from .paths import REPOSITORY, REFERENCE_FITS, CONFIG

MODEL_DIR = REPOSITORY / "models/hill"


@lru_cache(maxsize=1)
def model():
    return ModelAdapter.load("hill")


@lru_cache(maxsize=1)
def reference_fits():
    adapter = model()
    fits = load_accepted_fits(
        REFERENCE_FITS,
        expected_model="hill",
        expected_threshold=CONFIG["estimation"]["rmse_threshold"],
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


EXPECTED_FITS = len(reference_fits())
N_PARAMETERS = len(model().parameter_names)
N_SPECIES = len(model().species_names)
REACTION_IDS = tuple(
    sorted(
        model().equation.flux(
            0, model().default_initial_values(), model().default_parameters()
        )
    )
)
N_REACTIONS = len(REACTION_IDS)
ACTIVE_REACTIONS = tuple(r for r in REACTION_IDS if r not in (52, 53, 54, 55))
N_ACTIVE_REACTIONS = len(ACTIVE_REACTIONS)
N_CALIBRATION_VARIABLES = (
    len(model().estimated_parameter_names) + len(model().estimated_initial_names) + 7
)

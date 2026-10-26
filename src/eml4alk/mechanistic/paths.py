"""Run-scoped paths and shared numerical settings for Hill analyses."""

import os
from pathlib import Path
from ..config import load_config, resolve_project_path
from ..publication_style import configure_publication_style

REPOSITORY = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(
    os.environ.get("EML4ALK_CONFIG", REPOSITORY / "config.yaml")
).resolve()
CONFIG = load_config(CONFIG_PATH)
if "EML4ALK_ANALYSIS_DIR" not in os.environ:
    raise RuntimeError(
        "Use run_pipeline.py --stage mechanistic --model hill --run-id NAME."
    )
ANALYSIS = Path(os.environ["EML4ALK_ANALYSIS_DIR"]).resolve()
OUTPUTS = ANALYSIS / "tables"
FIGURES = ANALYSIS / "figures"
VALIDATION = ANALYSIS / "validation"
REFERENCE_FITS = (
    resolve_project_path(CONFIG, CONFIG["project"]["results_directory"])
    / "reference/hill"
)
WORKSPACE = REPOSITORY
DATA = REPOSITORY / "data"
ACCEPTED_FITS = REFERENCE_FITS
MODEL_SOURCE = REPOSITORY / "models/hill"
RANKING_SOURCE = REPOSITORY / "src/eml4alk"
DYNAMICS_TOLERANCE = float(CONFIG["simulation"]["solver"]["dynamics_tolerance"])
if CONFIG["simulation"]["solver"]["method"] != "BDF":
    raise ValueError("Mechanistic analyses currently require the BDF solver.")
# The original mechanistic statistics use this grid; reject silent changes.
if tuple(
    float(CONFIG["simulation"][k])
    for k in ("start_seconds", "end_seconds", "step_seconds")
) != (0.0, 1800.0, 1.0):
    raise ValueError(
        "Mechanistic analyses currently require 0–1800 seconds at 1-second sampling."
    )
MODEL_DICTIONARY_OUTPUT = OUTPUTS / "model_dictionary"
BASELINE_ENSEMBLE_OUTPUT = OUTPUTS / "baseline_ensemble"
REACTION_FLUX_OUTPUT = OUTPUTS / "reaction_flux"
REACTION_SANKEY_OUTPUT = OUTPUTS / "reaction_flux_sankey"
REACTION_CONTROL_OUTPUT = OUTPUTS / "reaction_control"
STRONG_REACTION_INHIBITION_OUTPUT = OUTPUTS / "strong_reaction_inhibition"
PARAMETER_ASSOCIATION_OUTPUT = OUTPUTS / "parameter_association"


def ensure_output_directories():
    for path in (
        OUTPUTS,
        FIGURES,
        VALIDATION,
        MODEL_DICTIONARY_OUTPUT,
        BASELINE_ENSEMBLE_OUTPUT,
        REACTION_FLUX_OUTPUT,
        REACTION_SANKEY_OUTPUT,
        REACTION_CONTROL_OUTPUT,
        STRONG_REACTION_INHIBITION_OUTPUT,
        PARAMETER_ASSOCIATION_OUTPUT,
    ):
        path.mkdir(parents=True, exist_ok=True)


configure_publication_style()

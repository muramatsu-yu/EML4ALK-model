"""Run-scoped paths and shared numerical settings for Hill analyses."""

import os
from pathlib import Path
from ..config import load_config, resolve_project_path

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
REFERENCE_FITS = (
    resolve_project_path(CONFIG, CONFIG["project"]["results_directory"])
    / "reference/hill"
)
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
REACTION_FLUX_OUTPUT = OUTPUTS / "reaction_flux"

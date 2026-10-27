"""Run the reaction-activity calculation and its two publication maps."""

import os
from pathlib import Path
import subprocess
import sys


def validate_reference_run(run_root, config_path, *, model_name="hill"):
    """Reject mixing an estimated run with the supplied reaction-activity fits."""
    from ..config import load_config, resolve_project_path
    from ..results import load_accepted_fits, parameter_long_table
    import pandas as pd

    if model_name not in {"hill", "mass_action"}:
        raise ValueError(f"Unknown reaction-activity model: {model_name}")
    model_dir = Path(run_root) / model_name
    if (model_dir / "manifest.csv").exists() or any(model_dir.glob("*.npz")):
        raise ValueError(
            f"Reaction-activity analysis uses the supplied {model_name} fits and cannot "
            "be attached to a run containing estimated fit archives. "
            "Use a separate --run-id for the supplied reference ensemble."
        )
    saved_paths = [
        path for suffix in (".csv", ".csv.gz")
        if (path := model_dir / f"analysis/tables/fitted_parameters{suffix}").is_file()
    ]
    if saved_paths:
        config = load_config(config_path)
        reference = (resolve_project_path(config, config["project"]["results_directory"])
                     / "reference" / model_name)
        fits = load_accepted_fits(reference, expected_model=model_name)
        keys = ["model", "fit_id", "seed", "parameter_type", "parameter_name"]
        original = parameter_long_table(fits).set_index(keys)["value"].sort_index()
        for saved_path in saved_paths:
            saved = pd.read_csv(saved_path, float_precision="round_trip")
            if not set([*keys, "value"]).issubset(saved.columns):
                raise ValueError(f"Saved fitted parameters lack required columns: {saved_path}")
            if not saved.set_index(keys)["value"].sort_index().equals(original):
                raise ValueError(
                    f"Saved {model_name} parameters in {saved_path} do not match the supplied "
                    "reaction-activity fits. Use a separate --run-id for the supplied "
                    "reference ensemble."
                )


def run_mechanistic(run_root, config_path, *, model_name="hill", plots_only=False):
    """Keep run-scoped analysis settings isolated from manuscript calculations."""
    validate_reference_run(run_root, config_path, model_name=model_name)
    repo = Path(__file__).resolve().parents[3]
    analysis = Path(run_root).resolve() / model_name / "analysis"
    env = {
        **os.environ,
        "EML4ALK_ANALYSIS_DIR": str(analysis),
        "EML4ALK_MODEL": model_name,
        "EML4ALK_CONFIG": str(Path(config_path).resolve()),
        "PYTHONPATH": os.pathsep.join(
            [str(repo / "src"), str(repo), os.environ.get("PYTHONPATH", "")]
        ),
    }
    modules = ["build_differential_activity_map"]
    if not plots_only:
        modules.insert(0, "run_reaction_flux_analysis")
    for module in modules:
        print(f"[{model_name}] reaction-activity stage:", module, flush=True)
        try:
            subprocess.run(
                [sys.executable, "-u", "-m", f"eml4alk.mechanistic.{module}"],
                cwd=repo, env=env, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                f"{model_name} reaction-activity stage {module} failed (exit code {exc.returncode})."
            ) from exc

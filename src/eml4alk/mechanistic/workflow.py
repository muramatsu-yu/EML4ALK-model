"""Run the reaction-activity calculation and its two publication maps."""

import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from ..provenance import build_run_metadata, write_run_metadata

STAGES = [
    ("dictionary", "build_model_dictionary"),
    ("activity", "run_reaction_flux_analysis"),
    ("differential-activity", "build_differential_activity_map"),
]


def validate_reference_run(run_root, config_path):
    """Reject mixing an estimated run with the supplied reaction-activity fits."""
    from ..config import load_config, resolve_project_path
    from ..results import load_accepted_fits, parameter_long_table
    import pandas as pd

    hill = Path(run_root) / "hill"
    if (hill / "manifest.csv").exists() or any(hill.glob("*.npz")):
        raise ValueError(
            "Reaction-activity analysis uses the supplied 42 Hill fits and cannot "
            "be attached to a run containing estimated fit archives. "
            "Use a separate --run-id for the supplied reference ensemble."
        )
    saved_paths = [
        path for suffix in (".csv", ".csv.gz")
        if (path := hill / f"analysis/tables/fitted_parameters{suffix}").is_file()
    ]
    if saved_paths:
        config = load_config(config_path)
        reference = resolve_project_path(config, config["project"]["results_directory"]) / "reference/hill"
        fits = load_accepted_fits(reference, expected_model="hill")
        keys = ["model", "fit_id", "seed", "parameter_type", "parameter_name"]
        original = parameter_long_table(fits).set_index(keys)["value"].sort_index()
        for saved_path in saved_paths:
            saved = pd.read_csv(saved_path, float_precision="round_trip")
            if not set([*keys, "value"]).issubset(saved.columns):
                raise ValueError(f"Saved fitted parameters lack required columns: {saved_path}")
            if not saved.set_index(keys)["value"].sort_index().equals(original):
                raise ValueError(
                    f"Saved Hill parameters in {saved_path} do not match the supplied "
                    "reaction-activity fits. Use a separate --run-id for the supplied "
                    "reference ensemble."
                )



def run_mechanistic(run_root, config_path, *, plots_only=False):
    validate_reference_run(run_root, config_path)
    repo = Path(__file__).resolve().parents[3]
    analysis = Path(run_root).resolve() / "hill/analysis"
    logs = analysis / "validation/logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "EML4ALK_ANALYSIS_DIR": str(analysis),
        "EML4ALK_CONFIG": str(Path(config_path).resolve()),
        "PYTHONPATH": os.pathsep.join(
            [str(repo / "src"), str(repo), os.environ.get("PYTHONPATH", "")]
        ),
    }
    stages = STAGES
    if plots_only:
        stages = [("plots", "replot")]
    else:
        start = os.environ.get("EML4ALK_MECHANISTIC_FROM", "dictionary")
        names = [s[0] for s in stages]
        if start not in names:
            raise ValueError(f"Unknown mechanistic stage {start}; choose {names}")
        stages = stages[names.index(start) :]
    sources = [
        Path(config_path),
        *sorted((repo / "src").rglob("*.py")),
        *sorted((repo / "models").rglob("*.py")),
        *sorted((repo / "results/reference").rglob("*.npz")),
        *sorted((repo / "results/reference").rglob("*.csv")),
    ]
    metadata = build_run_metadata(
        project_root=repo,
        command=sys.argv,
        hashed_files=sources,
        run_id=Path(run_root).name,
    )
    metadata.update(status="running", stages=[], refitting=False)
    record = analysis / "validation/mechanistic_execution.json"
    if record.exists():
        previous = json.loads(record.read_text())
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        write_run_metadata(logs / f"execution_before_{stamp}.json", previous)
        rerun_names = {stage for stage, _ in stages}
        metadata["stages"] = [
            entry
            for entry in previous.get("stages", [])
            if entry["stage"] in {name for name, _ in STAGES}
            and entry["stage"] not in rerun_names and entry["status"] == "complete"
        ]
    write_run_metadata(record, metadata)
    for stage, module in stages:
        args = [f"eml4alk.mechanistic.{module}"]
        command = [sys.executable, "-u", "-m", *args]
        entry = dict(
            stage=stage,
            status="running",
            command=command,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        metadata["stages"].append(entry)
        write_run_metadata(record, metadata)
        print("Reaction-activity stage:", stage, flush=True)
        with (logs / f"{stage}.log").open("w") as log:
            result = subprocess.run(
                command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        entry.update(
            returncode=result.returncode,
            status="complete" if result.returncode == 0 else "failed",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if result.returncode:
            metadata["status"] = "failed"
            write_run_metadata(record, metadata)
            raise RuntimeError(
                f"Reaction-activity stage {stage} failed; see {logs / (stage + '.log')}"
            )
        write_run_metadata(record, metadata)
    metadata["status"] = "complete"
    write_run_metadata(record, metadata)

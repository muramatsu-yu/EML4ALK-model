"""Run the additional Hill analyses in explicit, reproducible stages."""

import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from ..provenance import build_run_metadata, write_run_metadata

STAGES = [
    ("dictionary", "build_model_dictionary"),
    ("baseline", "run_baseline_ensemble"),
    ("activity", "run_reaction_flux_analysis"),
    ("sankey", "build_reaction_flux_sankey"),
    ("control", "run_reaction_control_analysis"),
    ("strong", "run_strong_reaction_inhibition_analysis"),
    ("associations", "run_parameter_association_analysis"),
    ("consistency", "analyze_activity_control_consistency"),
    ("focused-sankey", "build_focused_sankey_publication"),
    ("differential-sankey", "build_differential_activity_map"),
    ("variant-ratios", "plot_variant_activity_ratios"),
    ("swaps", "run_mechanism_swaps"),
    ("swap-validation", "validate_mechanism_swaps"),
    ("swap-analysis", "analyze_mechanism_swaps"),
]


def run_mechanistic(run_root, config_path, *, plots_only=False):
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
            if entry["stage"] not in rerun_names and entry["status"] == "complete"
        ]
    write_run_metadata(record, metadata)
    for stage, module in stages:
        if stage in {"control", "strong"}:
            args = ["eml4alk.mechanistic.parallel_control", module]
        else:
            args = [f"eml4alk.mechanistic.{module}"]
        if stage == "swaps":
            args += ["--workers", os.environ.get("EML4ALK_WORKERS", "1")]
        command = [sys.executable, "-u", "-m", *args]
        entry = dict(
            stage=stage,
            status="running",
            command=command,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        metadata["stages"].append(entry)
        write_run_metadata(record, metadata)
        print("Mechanistic stage:", stage, flush=True)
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
                f"Mechanistic stage {stage} failed; see {logs / (stage + '.log')}"
            )
        write_run_metadata(record, metadata)
    metadata["status"] = "complete"
    write_run_metadata(record, metadata)

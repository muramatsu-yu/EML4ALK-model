"""Create a local, versionable selection from a numerically verified run."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

CORE_STEMS = {
    "Figure2A_dose_response_single_agents",
    "Figure2B_dose_response_AKTVIII",
    "Figure4A_rank_heatmap_comparison",
    "Figure4B_rank_difference_comparison",
    "Figure4C_top_pairs_comparison",
    "FigureS3_time_courses",
    "FigureS4_protein_integrals",
    "FigureS5C_top_pairs_comparison",
    "FigureS6C_top_pairs_comparison",
    "FigureS9A_sensitivity_model_parameters",
    "FigureS9B_sensitivity_initial_concentrations",
}
ADDITIONAL_STEMS = {
    "full_reaction_activity_sankey",
    "differential_activity_untreated",
    "differential_activity_alk_inhibition_80",
    "differential_activity_paired_distributions",
    "activity_and_control_untreated",
    "activity_and_control_alk_inhibition_80",
    "paired_variant_consistency",
    "variant_activity_vs_control",
    "control_redistribution",
    "fit_error_and_pattern_consistency",
    "paired_variant_activity_and_signals",
    "signalling_control_heatmap",
    "local_vs_strong_log_response",
    "strong_80_signalling_response_heatmap",
    "robust_direct_rate_law_associations",
    "robust_paired_untreated_v3_v1_associations",
    "PI3K_input_routes",
    "activation_deactivation_balance",
    "baseline_signal_timecourses",
    "mechanism_contributions",
    "mechanism_swaps_control",
    "mechanism_swaps_signals",
}
EXCLUDED_TABLES = {
    "fit_level_trajectories.csv.gz",
    "paired_v3_minus_v1_trajectories.csv.gz",
    "reaction_flux_time_summary.csv.gz",
    "paired_v3_minus_v1_flux_time_summary.csv.gz",
    "strong_trajectory_summary.csv.gz",
}


def curate(run, destination):
    run = Path(run).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Preserve the existing collection: {destination}")
    validation = json.loads((run / "validation/numerical_validation.json").read_text())
    if validation["status"] != "passed":
        raise ValueError("Numerical validation must pass before curation.")
    figure_validation = json.loads(
        (run / "validation/figure_validation.json").read_text()
    )
    if figure_validation["status"] != "passed":
        raise ValueError("Figure validation must pass before curation.")
    selected = []
    for model in validation["models"]:
        base = run / model / "analysis"
        for path in (base / "tables").rglob("*"):
            if (
                path.is_file()
                and (path.suffix in {".csv", ".json"} or path.name.endswith(".csv.gz"))
                and path.name not in EXCLUDED_TABLES
            ):
                selected.append(path)
        for path in (base / "figures").rglob("*"):
            if (
                path.is_file()
                and path.stem in CORE_STEMS | ADDITIONAL_STEMS
                and path.suffix in {".png", ".pdf", ".svg", ".html"}
            ):
                selected.append(path)
    for path in (run / "validation").rglob("*"):
        if path.is_file() and (
            path.suffix == ".json"
            or path.name
            in {
                "summary.csv",
                "pair_ranking_summary.csv",
                "drug_pair_plot_conditions.csv",
                "pattern_classification_comparison.csv",
            }
            or path.stem
            in {"numerical_precision_comparison", "drug_pair_rank_comparison"}
        ):
            selected.append(path)
    destination.mkdir(parents=True)
    entries = []
    for source in sorted(set(selected)):
        relative = source.relative_to(run)
        target = destination / relative
        data = source.read_bytes()
        if source.suffix == ".csv":
            target = target.with_suffix(".csv.gz")
            packed = gzip.compress(data, mtime=0)
        else:
            packed = data
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(packed)
        entries.append(
            dict(
                path=str(target.relative_to(destination)),
                source_path=str(relative),
                source_sha256=hashlib.sha256(data).hexdigest(),
                sha256=hashlib.sha256(packed).hexdigest(),
                bytes=len(packed),
            )
        )
    manifest = dict(
        run_id=run.name,
        refitting=False,
        files=entries,
        total_bytes=sum(e["bytes"] for e in entries),
        reproduction=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_pipeline.py --run-id {run.name}_reproduced --workers 8",
        exclusions=[
            "dense trajectory intermediates",
            "mechanism checkpoints",
            "runtime logs",
            "narrative reports",
            "presentations",
            "biological benchmarking",
        ],
        csv_storage="CSV files compressed losslessly; source SHA256 is for the original uncompressed bytes",
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Curated {len(entries)} files; {manifest['total_bytes'] / 1024**2:.1f} MiB; {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    curate(args.run_root, args.destination)


if __name__ == "__main__":
    main()

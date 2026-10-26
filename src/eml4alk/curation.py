"""Explicitly save the manuscript figures and their source tables to reference."""

import argparse
import gzip
from pathlib import Path

from .pipeline import PAIR_ANALYSES

FORMATS = ("png", "pdf", "svg")
MANUSCRIPT_FIGURES = (
    "Figure2A_dose_response_single_agents", "Figure2B_dose_response_AKTVIII",
    "FigureS1A_dose_response_V1", "FigureS1B_dose_response_V3",
    "FigureS2A_parameter_distribution_model_parameter",
    "FigureS2B_parameter_distribution_initial_concentration",
    "FigureS2C_parameter_distribution_inhibition_constant",
    "FigureS2D_parameter_distribution_viability_parameter",
    "FigureS3_time_courses", "FigureS4_protein_integrals",
    "FigureS9A_sensitivity_model_parameters", "FigureS9B_sensitivity_initial_concentrations",
) + tuple(
    stem for _, _, rank, fit, flux in PAIR_ANALYSES
    for stem in (f"{rank}A_rank_heatmap_comparison", f"{rank}B_rank_difference_comparison",
                 f"{rank}C_top_pairs_comparison", f"{fit}A_parameter_set_ranks_V1_baseline",
                 f"{fit}B_parameter_set_ranks_V3_baseline", f"{flux}_reaction_flux_change")
)
ACTIVITY_FIGURES = (
    "Figure3A_reaction_activity_untreated", "Figure3B_reaction_activity_alk_inhibition_80",
)
# Exactly the inputs read by the existing manuscript redraw stage.
MANUSCRIPT_TABLES = (
    "dose_response_predictions.csv", "fitted_parameters.csv",
    "protein_integrals.csv", "sensitivity.csv",
) + tuple(f"{stem}{suffix}.csv" for suffix, *_ in PAIR_ANALYSES
          for stem in ("drug_pair_predictions", "drug_pair_rank_summary", "reaction_fluxes"))
ACTIVITY_TABLES = (
    "reaction_flux/integrated_reaction_flux_by_fit.csv.gz",
    "differential_activity/paired_activities.csv",
    "differential_activity/activity_contrasts.csv",
)


def selected_files(model):
    """Yield source and destination paths relative to analysis and reference/model."""
    for stem in MANUSCRIPT_FIGURES:
        for extension in FORMATS:
            path = Path("figures") / f"{stem}.{extension}"
            yield path, path
    for name in MANUSCRIPT_TABLES:
        yield Path("tables") / name, Path("tables") / (name + ".gz")
    if model == "hill":
        for stem in ACTIVITY_FIGURES:
            for extension in FORMATS:
                yield (Path("figures/differential_activity") / f"{stem}.{extension}",
                       Path("figures") / f"{stem}.{extension}")
        for name in ACTIVITY_TABLES:
            target = name if name.endswith(".gz") else name + ".gz"
            yield Path("tables") / name, Path("tables") / target


def curate(run, destination, *, models=("hill", "mass_action"), replace=False):
    """Copy a complete selection; validation reports and fit archives are not copied."""
    run, destination = Path(run).resolve(), Path(destination).resolve()
    selected = []
    for model in models:
        if model not in ("hill", "mass_action"):
            raise ValueError(f"Unknown model: {model}")
        for source_path, target_path in selected_files(model):
            source = run / model / "analysis" / source_path
            if not source.exists() and source.suffix == ".csv":
                source = source.with_suffix(".csv.gz")
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Complete the analysis and redraw before saving: {source}")
            target = destination / model / target_path
            if target.exists() and not replace:
                raise FileExistsError(f"Use --replace to explicitly update the existing selection: {target}")
            selected.append((source, target))
    # Check the entire selection before writing any destination files.
    for source, target in selected:
        data = source.read_bytes()
        if source.suffix == ".csv":
            data = gzip.compress(data, mtime=0)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
    print(f"Saved {len(selected)} figures and source tables to {destination}")
    return [target for _, target in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results/reference")
    parser.add_argument("--model", choices=("all", "hill", "mass_action"), default="all")
    parser.add_argument("--replace", action="store_true",
                        help="Explicitly replace selected figures and source tables")
    args = parser.parse_args()
    models = ("hill", "mass_action") if args.model == "all" else (args.model,)
    curate(args.run_root, args.destination, models=models, replace=args.replace)


if __name__ == "__main__":
    main()

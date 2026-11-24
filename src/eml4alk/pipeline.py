"""Top-level orchestration for estimation and downstream analyses."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .pathway_analysis import TABLE_FILENAMES, calculate_pathway_tables
from .pathway_plotting import plot_pathway_figures
from .config import estimation_seeds, load_config, resolve_project_path
from .data import load_training_data
from .drug_prediction import summarize_ranks
from .estimation import run_estimation
from .mechanistic_analysis import (
    simulate_ranked_fluxes, simulate_reaction_activities, summarize_reaction_activities,
)
from .reaction_activity_plotting import EDGES, plot_reaction_activity_maps
from .rank_comparison_plotting import plot_rank_comparisons
from .perturbations import scenarios_from_config
from .plotting import (
    plot_dose_responses,
    plot_manuscript_dose_responses,
    plot_manuscript_single_agents,
    plot_parameter_distributions,
    plot_parameter_set_rank_heatmaps,
    plot_rank_summaries,
    plot_sensitivity,
    plot_time_courses,
    plot_protein_integrals,
    plot_reaction_fluxes,
)
from .results import FitResult, load_accepted_fits, parameter_long_table, summarize_fit_values
from .sensitivity import simulate_sensitivity, summarize_sensitivity
from .simulation import (
    ModelAdapter,
    SimulationEngine,
    TimeCourses,
    simulate_dose_responses,
    simulate_pair_predictions,
    simulate_time_courses,
)


# Table suffix, activity setting, per-fit rank / flux figure prefixes.
PAIR_ANALYSES = (
    ("", "pair_activity_fraction", "Figure6", "FigureS6"),
    ("_high_inhibition", "high_inhibition_pair_activity_fraction", "FigureS4", "FigureS7"),
    ("_low_inhibition", "low_inhibition_pair_activity_fraction", "FigureS5", "FigureS8"),
)


class PipelineError(RuntimeError):
    """Raised for an actionable failure in a requested pipeline stage."""


def _new_run_id() -> str:
    """Use sortable Japan time for output directories."""
    return datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d_%H-%M-%S")


def _validate_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value):
        raise PipelineError(
            "run_id must be 1–100 characters using letters, digits, '.', '_', or '-'."
        )
    return value


def _selected_models(config: dict[str, Any], selection: str) -> tuple[str, ...]:
    configured = tuple(str(item) for item in config["project"]["models"])
    if selection == "all":
        return configured
    if selection not in configured:
        raise PipelineError(f"Model {selection!r} is not enabled in config.yaml.")
    return (selection,)


def _write_pair_outputs(
    *, viability_engine: SimulationEngine, dynamics_engine: SimulationEngine,
    fits: Sequence[FitResult], config: dict[str, Any], tables_dir: Path,
    time_points: np.ndarray, pair_activity_fraction: float, suffix: str,
) -> dict[str, pd.DataFrame]:
    """Use the same analysis for the main and supplementary inhibition strengths."""
    variants = tuple(config["project"]["variants"])
    scenarios = scenarios_from_config(config)
    ranked = simulate_pair_predictions(
        engine=viability_engine, fits=fits, variants=variants, scenarios=scenarios,
        pair_activity_fraction=pair_activity_fraction,
        rank_method=str(config["drug_prediction"]["rank_method"]),
    )
    rank_summary = summarize_ranks(ranked)
    fluxes, selected_pairs = simulate_ranked_fluxes(
        engine=dynamics_engine, fits=fits, variants=variants, scenarios=scenarios,
        rank_summary=rank_summary, pair_activity_fraction=pair_activity_fraction,
        top_n=int(config["plotting"]["top_pairs"]),
        time_points=time_points,
    )
    flux_summary = summarize_fit_values(
        fluxes, ["model", "variant", "scenario", "condition", "reaction"],
        ["mean_flux", "matched_change_percent"],
    )
    for name, frame in (
        ("drug_pair_predictions", ranked), ("drug_pair_rank_summary", rank_summary),
        ("reaction_fluxes", fluxes), ("reaction_flux_summary", flux_summary),
        ("flux_selected_pairs", selected_pairs),
    ):
        frame.to_csv(tables_dir / f"{name}{suffix}.csv", index=False)
    return {f"ranked{suffix}": ranked, f"rank_summary{suffix}": rank_summary,
            f"fluxes{suffix}": fluxes}


def _write_prediction_outputs(
    *, viability_engine: SimulationEngine, dynamics_engine: SimulationEngine,
    fits: Sequence[FitResult], processed: pd.DataFrame,
    config: dict[str, Any], tables_dir: Path,
) -> tuple[dict[str, pd.DataFrame], TimeCourses]:
    variants = tuple(config["project"]["variants"])
    dose = simulate_dose_responses(engine=viability_engine, fits=fits, processed_data=processed)
    time_courses, protein_integrals = simulate_time_courses(
        engine=dynamics_engine, fits=fits, variants=variants,
        time_step_seconds=float(config["simulation"]["time_course_step_seconds"]),
    )
    parameters = parameter_long_table(fits)
    activities = simulate_reaction_activities(
        engine=dynamics_engine, fits=fits, variants=variants,
    )
    pairs, activity_summary = summarize_reaction_activities(activities, tuple(EDGES))
    tables_dir.mkdir(parents=True, exist_ok=True)
    dose.to_csv(tables_dir / "dose_response_predictions.csv", index=False)
    parameters.to_csv(tables_dir / "fitted_parameters.csv", index=False)
    protein_integrals.to_csv(tables_dir / "protein_integrals.csv", index=False)
    for name, frame in (("reaction_activities", activities),
                        ("paired_reaction_activities", pairs),
                        ("reaction_activity_summary", activity_summary)):
        frame.to_csv(tables_dir / f"{name}.csv", index=False)
    tables = {"dose": dose, "parameters": parameters, "protein_integrals": protein_integrals,
              "reaction_activity_summary": activity_summary}
    for suffix, key, *_ in PAIR_ANALYSES:
        tables.update(_write_pair_outputs(
            viability_engine=viability_engine, dynamics_engine=dynamics_engine,
            fits=fits, config=config, tables_dir=tables_dir,
            time_points=time_courses.time_seconds,
            pair_activity_fraction=float(config["drug_prediction"][key]), suffix=suffix,
        ))
    return tables, time_courses


def _write_sensitivity_outputs(
    *,
    engine: SimulationEngine,
    fits: Sequence[FitResult],
    config: dict[str, Any],
    tables_dir: Path,
) -> dict[str, pd.DataFrame]:
    raw = simulate_sensitivity(
        engine=engine,
        fits=list(fits),
        variants=tuple(str(item) for item in config["project"]["variants"]),
        relative_step=float(config["sensitivity"]["relative_step"]),
    )
    summary = summarize_sensitivity(raw)
    tables_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(tables_dir / "sensitivity.csv", index=False)
    summary.to_csv(tables_dir / "sensitivity_summary.csv", index=False)
    return {"sensitivity": raw, "sensitivity_summary": summary}


def _generate_plots(
    *,
    model_name: str,
    processed: pd.DataFrame,
    time_courses: TimeCourses,
    prediction_tables: dict[str, pd.DataFrame],
    sensitivity_tables: dict[str, pd.DataFrame],
    figures_dir: Path,
    config: dict[str, Any],
) -> None:
    """Render the manuscript figures from the current numerical analysis."""

    export = {
        "formats": tuple(str(item) for item in config["plotting"]["formats"]),
        "dpi": int(config["plotting"]["dpi"]),
    }
    if prediction_tables:
        plot_reaction_activity_maps(
            prediction_tables["reaction_activity_summary"], figures_dir, model_name=model_name, **export,
        )
        plot_protein_integrals(
            prediction_tables["protein_integrals"], figures_dir, model_name=model_name, **export,
        )
        plot_dose_responses(
            processed, prediction_tables["dose"], figures_dir, model_name=model_name, **export,
        )
        plot_manuscript_dose_responses(
            processed, prediction_tables["dose"], figures_dir, model_name=model_name, **export,
        )
        plot_manuscript_single_agents(
            processed, prediction_tables["dose"], figures_dir, model_name=model_name, **export,
        )
        plot_time_courses(
            time_courses, figures_dir, model_name=model_name, **export,
        )
        plot_parameter_distributions(
            prediction_tables["parameters"], figures_dir, model_name=model_name, **export,
        )
        scenarios = scenarios_from_config(config)
        top_n = int(config["plotting"]["top_pairs"])
        summaries_by_strength = {}
        ranks_by_strength = {}
        for suffix, _, fit_prefix, flux_prefix in PAIR_ANALYSES:
            # Use the saved perturbations so redraws describe the actual analysis.
            inhibitions = np.unique(prediction_tables[f"ranked{suffix}"][
                ["target_a_inhibition", "target_b_inhibition"]].to_numpy(dtype=float))
            if len(inhibitions) != 1 or not 0 < inhibitions[0] < 1:
                raise PipelineError("Pair-inhibition figures require one shared inhibition fraction.")
            pair_inhibition = float(inhibitions[0])
            summaries_by_strength[pair_inhibition] = prediction_tables[f"rank_summary{suffix}"]
            ranks_by_strength[pair_inhibition] = prediction_tables[f"ranked{suffix}"]
            plot_parameter_set_rank_heatmaps(
                prediction_tables[f"ranked{suffix}"], figures_dir, model_name=model_name, **export,
                pair_inhibition=pair_inhibition,
                figure_prefix=fit_prefix,
            )
            plot_reaction_fluxes(
                prediction_tables[f"fluxes{suffix}"], figures_dir,
                pair_inhibition=pair_inhibition,
                reactions=config["plotting"].get("flux_reactions", [3, 6, 12, 15, 20, 23, 39, 44]),
                model_name=model_name, figure_prefix=flux_prefix, **export,
            )
        plot_rank_comparisons(summaries_by_strength, figures_dir, scenarios=scenarios,
                              model_name=model_name, **export)
        plot_rank_summaries(summaries_by_strength, figures_dir, ranked_predictions=ranks_by_strength,
                            top_n=top_n, model_name=model_name, **export)
    if sensitivity_tables:
        plot_sensitivity(
            sensitivity_tables["sensitivity"], figures_dir, model_name=model_name, **export,
        )


def _read_plot_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise PipelineError(f"Missing saved analysis table: {path}. Run the analysis first.")
    try:
        frame = pd.read_csv(path, float_precision="round_trip")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise PipelineError(f"Cannot read saved analysis table {path}: {exc}") from exc
    if frame.empty:
        raise PipelineError(f"Saved analysis table is empty: {path}.")
    return frame


def _load_plot_fits(run_root: Path, model_name: str, parameters: pd.DataFrame) -> list[FitResult]:
    """Load the original fit archives and check them against the saved analysis."""
    archive_dir = run_root / model_name
    if not (archive_dir / "manifest.csv").is_file():
        archive_dir = run_root.parent.parent / "reference" / model_name
    keys = ["model", "fit_id", "seed", "parameter_type", "parameter_name"]
    if not set([*keys, "value"]).issubset(parameters.columns):
        raise PipelineError(f"Saved parameter table lacks required columns for {model_name!r}.")
    try:
        available = load_accepted_fits(archive_dir, expected_model=model_name)
        by_id = {fit.fit_id: fit for fit in available}
        fits = [by_id[fit_id] for fit_id in sorted(set(parameters["fit_id"]))]
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise PipelineError(
            f"Fit archives for saved {model_name!r} analysis are unavailable or invalid: {exc}"
        ) from exc
    saved = parameters.set_index(keys)["value"].sort_index()
    archived = parameter_long_table(fits).set_index(keys)["value"].sort_index()
    if not saved.equals(archived):
        raise PipelineError(f"Fit archives do not match saved parameters for {model_name!r}.")
    return fits


def _replot_saved_run(run_root: Path, models: Sequence[str], config: dict[str, Any]) -> Path:
    """Read saved tables and redraw figures, recalculating only time courses."""
    processed = _read_plot_csv(run_root / "processed_training_data.csv")
    filenames = {
        "dose": "dose_response_predictions.csv",
        "protein_integrals": "protein_integrals.csv", "sensitivity": "sensitivity.csv",
        "reaction_activity_summary": "reaction_activity_summary.csv",
    }
    for suffix, *_ in PAIR_ANALYSES:
        for name, stem in (("ranked", "drug_pair_predictions"),
                           ("rank_summary", "drug_pair_rank_summary"),
                           ("fluxes", "reaction_fluxes")):
            filenames[f"{name}{suffix}"] = f"{stem}{suffix}.csv"
    for model_name in models:
        tables_dir = run_root / model_name / "analysis" / "tables"
        figures_dir = run_root / model_name / "analysis" / "figures"
        parameters = _read_plot_csv(tables_dir / "fitted_parameters.csv")
        fits = _load_plot_fits(run_root, model_name, parameters)
        if any((tables_dir / name).exists() for name in TABLE_FILENAMES):
            plot_pathway_figures(tables_dir, figures_dir, model_name=model_name,
                                 formats=config["plotting"]["formats"])
            if not (tables_dir / "dose_response_predictions.csv").exists():
                continue
        elif not (run_root / model_name / "manifest.csv").is_file():
            raise PipelineError(
                f"Figures 4B, 7A and 7B need the saved {model_name} pathway tables. "
                f"Run --stage pathway --model {model_name} --run-id {run_root.name}, then redraw."
            )
        prediction = {name: _read_plot_csv(tables_dir / filename) for name, filename in filenames.items()}
        prediction["parameters"] = parameters
        sensitivity = {"sensitivity": prediction.pop("sensitivity")}
        model = ModelAdapter.load(model_name)
        print(f"[{model_name}] recalculating baseline time courses and redrawing saved analyses")
        time_courses, _ = simulate_time_courses(
            engine=SimulationEngine.from_config(model, config, profile="dynamics"),
            fits=fits, variants=tuple(config["project"]["variants"]),
            time_step_seconds=float(config["simulation"]["time_course_step_seconds"]),
        )
        _generate_plots(
            model_name=model_name, processed=processed, time_courses=time_courses,
            prediction_tables=prediction, sensitivity_tables=sensitivity,
            figures_dir=figures_dir, config=config,
        )
    print(f"Pipeline output: {run_root}")
    return run_root


def run_pipeline(
    *,
    config_path: str | Path,
    estimate: bool,
    model_selection: str,
    stage: str,
    run_id: str | None,
) -> Path:
    """Execute estimation or reference analysis and return the run directory."""

    if stage not in {"all", "prediction", "sensitivity", "pathway", "plots"}:
        raise PipelineError(f"Unsupported stage: {stage!r}.")
    if stage == "plots" and (estimate or not run_id):
        raise PipelineError("--stage plots requires --run-id and cannot be combined with --estimate.")
    if stage == "pathway" and estimate:
        raise PipelineError("--stage pathway uses the supplied reference fits.")
    config = load_config(config_path)
    models = _selected_models(config, model_selection)
    data_path = resolve_project_path(config, config["project"]["data_file"])
    results_root = resolve_project_path(config, config["project"]["results_directory"])
    chosen_run_id = _validate_run_id(run_id or _new_run_id())
    run_root = results_root / "runs" / chosen_run_id
    if run_id is None and (run_root.exists() or run_root.is_symlink()):
        raise PipelineError(f"A run already exists for this timestamp: {run_root}. Retry or supply --run-id.")
    if stage == "plots":
        return _replot_saved_run(run_root, models, config)
    if estimate:
        processed = load_training_data(data_path)
    else:
        # Keep the experimental normalization paired with the published fits.
        processed = pd.read_csv(results_root / "reference" / "processed_training_data.csv")

    fits_by_model: dict[str, list[FitResult]] = {}
    if estimate:
        for model_name in models:
            model_output = run_root / model_name
            fits_by_model[model_name] = run_estimation(
                model_name=model_name,
                config=config,
                training_data=processed,
                output_directory=model_output,
                seeds=estimation_seeds(config),
            )
    else:
        for model_name in models:
            reference = results_root / "reference" / model_name
            try:
                fits_by_model[model_name] = load_accepted_fits(
                    reference,
                    expected_model=model_name,
                    expected_threshold=float(config["estimation"]["rmse_threshold"]),
                    minimum_count=int(config["estimation"]["minimum_accepted_sets"]),
                )
            except (FileNotFoundError, ValueError) as exc:
                raise PipelineError(
                    f"Published reference fits for {model_name!r} are unavailable or invalid: {exc}"
                ) from exc

    run_root.mkdir(parents=True, exist_ok=True)
    processed.to_csv(run_root / "processed_training_data.csv", index=False)

    for model_name in models:
        print(f"[{model_name}] using {len(fits_by_model[model_name])} accepted fits")
        model = ModelAdapter.load(model_name)
        viability_engine = SimulationEngine.from_config(model, config, profile="viability")
        dynamics_engine = SimulationEngine.from_config(model, config, profile="dynamics")
        analysis_dir = run_root / model_name / "analysis"
        tables_dir = analysis_dir / "tables"
        figures_dir = analysis_dir / "figures"
        time_courses: TimeCourses | None = None
        prediction_tables: dict[str, pd.DataFrame] = {}
        sensitivity_tables: dict[str, pd.DataFrame] = {}
        if not estimate and stage in {"all", "prediction", "pathway"}:
            calculate_pathway_tables(fits_by_model[model_name], config, tables_dir)
            if stage == "pathway":
                parameter_long_table(fits_by_model[model_name]).to_csv(
                    tables_dir / "fitted_parameters.csv", index=False,
                )
        if stage in {"all", "prediction"}:
            prediction_tables, time_courses = _write_prediction_outputs(
                viability_engine=viability_engine,
                dynamics_engine=dynamics_engine,
                fits=fits_by_model[model_name],
                processed=processed,
                config=config,
                tables_dir=tables_dir,
            )
        if stage in {"all", "sensitivity"}:
            sensitivity_tables = _write_sensitivity_outputs(
                engine=dynamics_engine,
                fits=fits_by_model[model_name],
                config=config,
                tables_dir=tables_dir,
            )
        if stage == "all":
            assert time_courses is not None
            _generate_plots(
                model_name=model_name,
                processed=processed,
                time_courses=time_courses,
                prediction_tables=prediction_tables,
                sensitivity_tables=sensitivity_tables,
                figures_dir=figures_dir,
                config=config,
            )
            if not estimate:
                plot_pathway_figures(tables_dir, figures_dir, model_name=model_name,
                                     formats=config["plotting"]["formats"])
    print(f"Pipeline output: {run_root}")
    return run_root

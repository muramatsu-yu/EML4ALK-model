"""Load and validate the analysis configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when the pipeline configuration is incomplete or inconsistent."""


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing configuration key: {context}.{key}")
    return mapping[key]


def _load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ConfigError(
                f"{path} is not JSON-compatible YAML and PyYAML is unavailable."
            ) from exc
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ConfigError("The top-level configuration value must be a mapping.")
    return value


def _validate(config: dict[str, Any]) -> None:
    project = _require(config, "project", "config")
    simulation = _require(config, "simulation", "config")
    estimation = _require(config, "estimation", "config")
    training = _require(config, "training_conditions", "config")
    prediction = _require(config, "drug_prediction", "config")
    sensitivity = _require(config, "sensitivity", "config")

    if not isinstance(project.get("models"), list) or not project["models"]:
        raise ConfigError("project.models must be a non-empty list.")
    unknown_models = set(project["models"]) - {"hill", "mass_action"}
    if unknown_models:
        raise ConfigError(f"Unsupported models: {sorted(unknown_models)}")
    if project.get("variants") != ["V1", "V3"]:
        raise ConfigError("project.variants must be ['V1', 'V3'].")

    start = float(_require(simulation, "start_seconds", "simulation"))
    end = float(_require(simulation, "end_seconds", "simulation"))
    step = float(_require(simulation, "step_seconds", "simulation"))
    if not (start < end and step > 0):
        raise ConfigError("Simulation times must satisfy start < end and step > 0.")
    time_course_step = float(_require(simulation, "time_course_step_seconds", "simulation"))
    if not math.isfinite(time_course_step) or time_course_step <= 0:
        raise ConfigError("simulation.time_course_step_seconds must be finite and positive.")
    if simulation.get("signal_metric") != "mean":
        raise ConfigError("simulation.signal_metric must be 'mean'.")
    solver = _require(simulation, "solver", "simulation")
    if solver.get("method") != "BDF":
        raise ConfigError("simulation.solver.method must be 'BDF'.")
    for profile in ("viability", "dynamics"):
        key = f"{profile}_tolerance"
        tolerance = float(_require(solver, key, "simulation.solver"))
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ConfigError(f"simulation.solver.{key} must be finite and positive.")

    seed_start = int(_require(estimation, "seed_start", "estimation"))
    seed_end = int(_require(estimation, "seed_end", "estimation"))
    if seed_start < 0 or seed_end < seed_start:
        raise ConfigError("The estimation seed range is invalid.")
    if estimation.get("method") != "differential_evolution":
        raise ConfigError("estimation.method must be 'differential_evolution'.")
    if estimation.get("strategy") != "best1bin":
        raise ConfigError("estimation.strategy must be 'best1bin'.")
    if int(estimation.get("max_iterations", 0)) < 1:
        raise ConfigError("estimation.max_iterations must be positive.")
    if int(estimation.get("population_size", 0)) < 1:
        raise ConfigError("estimation.population_size must be positive.")
    mutation = estimation.get("mutation")
    if (
        not isinstance(mutation, list)
        or len(mutation) != 2
        or not 0 <= float(mutation[0]) < float(mutation[1]) < 2
    ):
        raise ConfigError("estimation.mutation must be an increasing two-value list in [0, 2).")
    if not 0 <= float(estimation.get("recombination", -1)) <= 1:
        raise ConfigError("estimation.recombination must lie in [0, 1].")
    if estimation.get("initialization") != "latinhypercube":
        raise ConfigError("estimation.initialization must be 'latinhypercube'.")
    if estimation.get("updating") != "deferred":
        raise ConfigError("estimation.updating must be 'deferred'.")
    if float(estimation.get("relative_tolerance", -1)) < 0:
        raise ConfigError("estimation.relative_tolerance cannot be negative.")
    if float(estimation.get("absolute_tolerance", -1)) < 0:
        raise ConfigError("estimation.absolute_tolerance cannot be negative.")
    workers = int(estimation.get("workers", 0))
    if workers == 0 or workers < -1:
        raise ConfigError("estimation.workers must be -1 or a positive integer.")
    if float(estimation.get("log10_half_width", 0)) <= 0:
        raise ConfigError("estimation.log10_half_width must be positive.")
    if float(estimation.get("initial_inhibition_constant", 0)) <= 0:
        raise ConfigError("estimation.initial_inhibition_constant must be positive.")
    if float(estimation.get("rmse_threshold", 0)) <= 0:
        raise ConfigError("estimation.rmse_threshold must be positive.")
    if int(estimation.get("minimum_accepted_sets", 0)) < 1:
        raise ConfigError("estimation.minimum_accepted_sets must be at least one.")

    fixed_lor = float(
        _require(training, "fixed_lorlatinib_concentration", "training_conditions")
    )
    if fixed_lor < 0:
        raise ConfigError("The fixed lorlatinib concentration cannot be negative.")
    if training.get("fixed_lorlatinib_unit") != project.get("concentration_unit"):
        raise ConfigError("The fixed LOR and dataset concentration units must match.")

    for key in ("pair_activity_fraction", "high_inhibition_pair_activity_fraction",
                "low_inhibition_pair_activity_fraction"):
        fraction = float(_require(prediction, key, "drug_prediction"))
        if not 0 < fraction < 1:
            raise ConfigError(f"drug_prediction.{key} must lie between 0 and 1.")
    scenarios = prediction.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ConfigError("drug_prediction.scenarios must be a non-empty list.")
    scenario_names = [scenario.get("name") for scenario in scenarios]
    if len(set(scenario_names)) != len(scenario_names):
        raise ConfigError("Drug-prediction scenario names must be unique.")

    if sensitivity.get("difference_scheme") != "central":
        raise ConfigError("sensitivity.difference_scheme must be 'central'.")
    relative_step = float(_require(sensitivity, "relative_step", "sensitivity"))
    if not 0 < relative_step < 1:
        raise ConfigError("sensitivity.relative_step must lie between 0 and 1.")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a JSON-compatible YAML configuration file.

    Relative project paths remain relative in the returned mapping. Call
    :func:`resolve_project_path` at the boundary where a filesystem path is
    needed.
    """

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")
    config = _load_yaml_or_json(config_path)
    _validate(config)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(config_path.parent)
    return config


def resolve_project_path(config: Mapping[str, Any], value: str | Path) -> Path:
    """Resolve a configured path relative to the directory containing config."""

    path = Path(value)
    if path.is_absolute():
        return path
    root = Path(str(config["_project_root"]))
    return (root / path).resolve()


def estimation_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the inclusive, deterministic seed sequence from configuration."""

    estimation = config["estimation"]
    return tuple(range(int(estimation["seed_start"]), int(estimation["seed_end"]) + 1))

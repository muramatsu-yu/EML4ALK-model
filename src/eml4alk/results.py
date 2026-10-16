"""Fit archives, acceptance selection, parameter tables, and across-fit summaries."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCHEMA_VERSION = 1
MANIFEST_COLUMNS = (
    "model",
    "seed",
    "final_rmse",
    "rmse_threshold",
    "accepted",
    "termination_reason",
    "parameter_file",
    "optimizer_settings",
    "created_at_utc",
)


class ResultValidationError(ValueError):
    """Raised when a fit archive and its manifest do not agree."""


@dataclass(frozen=True)
class FitResult:
    """All values produced by one independent parameter-estimation seed."""

    model: str
    seed: int
    final_rmse: float
    rmse_threshold: float
    accepted: bool
    termination_reason: str
    parameters: np.ndarray
    parameter_names: tuple[str, ...]
    initial_values: np.ndarray
    species_names: tuple[str, ...]
    estimated_parameter_names: tuple[str, ...]
    estimated_initial_names: tuple[str, ...]
    viability_intercept: int
    akt_coefficient: float
    erk_coefficient: float
    inhibitor_names: tuple[str, ...]
    inhibitor_values: np.ndarray
    optimizer_settings: Mapping[str, Any] = field(default_factory=dict)
    signal_metric: str = "mean"
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: int = SCHEMA_VERSION

    @property
    def fit_id(self) -> str:
        return f"fit_seed{self.seed:03d}"

    @property
    def filename(self) -> str:
        status = "pass" if self.accepted else "fail"
        return f"{self.fit_id}_rmse{self.final_rmse:.3f}_{status}.npz"

    @property
    def inhibitor_constants(self) -> dict[str, float]:
        return dict(zip(self.inhibitor_names, self.inhibitor_values.astype(float)))

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ResultValidationError(
                f"Unsupported fit schema {self.schema_version}; expected {SCHEMA_VERSION}."
            )
        if self.model not in {"hill", "mass_action"}:
            raise ResultValidationError(f"Unsupported model in fit: {self.model!r}")
        if self.seed < 0:
            raise ResultValidationError("Fit seed cannot be negative.")
        if not np.isfinite(self.final_rmse) or self.final_rmse < 0:
            raise ResultValidationError("final_rmse must be finite and non-negative.")
        if not np.isfinite(self.rmse_threshold) or self.rmse_threshold <= 0:
            raise ResultValidationError("rmse_threshold must be finite and positive.")
        expected_acceptance = self.final_rmse <= self.rmse_threshold
        if bool(self.accepted) != expected_acceptance:
            raise ResultValidationError(
                "accepted must equal (final_rmse <= rmse_threshold)."
            )
        if not self.termination_reason:
            raise ResultValidationError("termination_reason cannot be empty.")
        parameters = np.asarray(self.parameters, dtype=float)
        initials = np.asarray(self.initial_values, dtype=float)
        inhibitors = np.asarray(self.inhibitor_values, dtype=float)
        if parameters.ndim != 1 or len(parameters) != len(self.parameter_names):
            raise ResultValidationError("Parameter values and names are not aligned.")
        if initials.ndim != 1 or len(initials) != len(self.species_names):
            raise ResultValidationError("Initial values and species names are not aligned.")
        if inhibitors.ndim != 1 or len(inhibitors) != len(self.inhibitor_names):
            raise ResultValidationError("Inhibitor values and names are not aligned.")
        if not all(np.all(np.isfinite(values)) for values in (parameters, initials, inhibitors)):
            raise ResultValidationError("Fit arrays must contain only finite values.")
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ResultValidationError("Parameter names must be unique.")
        if len(set(self.species_names)) != len(self.species_names):
            raise ResultValidationError("Species names must be unique.")
        if len(set(self.inhibitor_names)) != len(self.inhibitor_names):
            raise ResultValidationError("Inhibitor names must be unique.")
        if not set(self.estimated_parameter_names).issubset(self.parameter_names):
            raise ResultValidationError("Unknown name in estimated_parameter_names.")
        if not set(self.estimated_initial_names).issubset(self.species_names):
            raise ResultValidationError("Unknown name in estimated_initial_names.")
        if self.viability_intercept not in {-1, 1}:
            raise ResultValidationError("viability_intercept must be +1 or -1.")
        if self.akt_coefficient < 0 or self.erk_coefficient < 0:
            raise ResultValidationError("Viability coefficients must be non-negative.")
        if not np.isfinite(self.akt_coefficient) or not np.isfinite(self.erk_coefficient):
            raise ResultValidationError("Viability coefficients must be finite.")
        if self.signal_metric != "mean":
            raise ResultValidationError("This release expects signal_metric='mean'.")


def _string_array(values: Iterable[str]) -> np.ndarray:
    return np.asarray(tuple(values), dtype=np.str_)


def save_fit(result: FitResult, directory: str | Path) -> Path:
    """Validate and atomically save one fit as a compressed NPZ archive."""

    result.validate()
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / result.filename
    temporary = path.with_name(f".{path.name}.tmp")
    payload = {
        "schema_version": np.asarray(result.schema_version, dtype=np.int64),
        "model": np.asarray(result.model, dtype=np.str_),
        "seed": np.asarray(result.seed, dtype=np.int64),
        "final_rmse": np.asarray(result.final_rmse, dtype=float),
        "rmse_threshold": np.asarray(result.rmse_threshold, dtype=float),
        "accepted": np.asarray(result.accepted, dtype=np.bool_),
        "termination_reason": np.asarray(result.termination_reason, dtype=np.str_),
        "parameters": np.asarray(result.parameters, dtype=float),
        "parameter_names": _string_array(result.parameter_names),
        "initial_values": np.asarray(result.initial_values, dtype=float),
        "species_names": _string_array(result.species_names),
        "estimated_parameter_names": _string_array(result.estimated_parameter_names),
        "estimated_initial_names": _string_array(result.estimated_initial_names),
        "viability_intercept": np.asarray(result.viability_intercept, dtype=np.int64),
        "akt_coefficient": np.asarray(result.akt_coefficient, dtype=float),
        "erk_coefficient": np.asarray(result.erk_coefficient, dtype=float),
        "inhibitor_names": _string_array(result.inhibitor_names),
        "inhibitor_values": np.asarray(result.inhibitor_values, dtype=float),
        "optimizer_settings_json": np.asarray(
            json.dumps(dict(result.optimizer_settings), sort_keys=True), dtype=np.str_
        ),
        "signal_metric": np.asarray(result.signal_metric, dtype=np.str_),
        "created_at_utc": np.asarray(result.created_at_utc, dtype=np.str_),
    }
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)
    return path


def _scalar(archive: Any, name: str) -> Any:
    if name not in archive:
        raise ResultValidationError(f"Fit archive is missing field {name!r}.")
    value = archive[name]
    if np.asarray(value).ndim != 0:
        raise ResultValidationError(f"Fit field {name!r} must be scalar.")
    return np.asarray(value).item()


def load_fit(path: str | Path) -> FitResult:
    """Load a pickle-free fit archive and validate all names and shapes."""

    fit_path = Path(path)
    if not fit_path.is_file():
        raise FileNotFoundError(f"Fit archive not found: {fit_path}")
    try:
        with np.load(fit_path, allow_pickle=False) as archive:
            result = FitResult(
                schema_version=int(_scalar(archive, "schema_version")),
                model=str(_scalar(archive, "model")),
                seed=int(_scalar(archive, "seed")),
                final_rmse=float(_scalar(archive, "final_rmse")),
                rmse_threshold=float(_scalar(archive, "rmse_threshold")),
                accepted=bool(_scalar(archive, "accepted")),
                termination_reason=str(_scalar(archive, "termination_reason")),
                parameters=np.asarray(archive["parameters"], dtype=float),
                parameter_names=tuple(str(item) for item in archive["parameter_names"]),
                initial_values=np.asarray(archive["initial_values"], dtype=float),
                species_names=tuple(str(item) for item in archive["species_names"]),
                estimated_parameter_names=tuple(
                    str(item) for item in archive["estimated_parameter_names"]
                ),
                estimated_initial_names=tuple(
                    str(item) for item in archive["estimated_initial_names"]
                ),
                viability_intercept=int(_scalar(archive, "viability_intercept")),
                akt_coefficient=float(_scalar(archive, "akt_coefficient")),
                erk_coefficient=float(_scalar(archive, "erk_coefficient")),
                inhibitor_names=tuple(str(item) for item in archive["inhibitor_names"]),
                inhibitor_values=np.asarray(archive["inhibitor_values"], dtype=float),
                optimizer_settings=json.loads(str(_scalar(archive, "optimizer_settings_json"))),
                signal_metric=str(_scalar(archive, "signal_metric")),
                created_at_utc=str(_scalar(archive, "created_at_utc")),
            )
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ResultValidationError(f"Invalid fit archive {fit_path}: {exc}") from exc
    result.validate()
    return result


def manifest_row(result: FitResult, parameter_file: str) -> dict[str, object]:
    """Build one normalized manifest record from a validated fit."""

    result.validate()
    return {
        "model": result.model,
        "seed": result.seed,
        "final_rmse": result.final_rmse,
        "rmse_threshold": result.rmse_threshold,
        "accepted": result.accepted,
        "termination_reason": result.termination_reason,
        "parameter_file": parameter_file,
        "optimizer_settings": json.dumps(dict(result.optimizer_settings), sort_keys=True),
        "created_at_utc": result.created_at_utc,
    }


def read_manifest(directory: str | Path) -> pd.DataFrame:
    """Read and validate a model manifest without selecting by filenames."""

    path = Path(directory) / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Result manifest not found: {path}. Generate fits or add published reference fits."
        )
    frame = pd.read_csv(path)
    missing = set(MANIFEST_COLUMNS) - set(frame.columns)
    if missing:
        raise ResultValidationError(f"Manifest is missing columns: {sorted(missing)}")
    frame = frame.loc[:, MANIFEST_COLUMNS].copy()
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    frame["final_rmse"] = pd.to_numeric(frame["final_rmse"], errors="raise")
    frame["rmse_threshold"] = pd.to_numeric(frame["rmse_threshold"], errors="raise")
    accepted_text = frame["accepted"].astype(str).str.lower()
    if not accepted_text.isin({"true", "false"}).all():
        raise ResultValidationError("Manifest accepted values must be true or false.")
    frame["accepted"] = accepted_text == "true"
    if frame["seed"].duplicated().any():
        raise ResultValidationError("Manifest contains duplicate seeds.")
    computed = frame["final_rmse"] <= frame["rmse_threshold"]
    if not np.array_equal(frame["accepted"].to_numpy(bool), computed.to_numpy(bool)):
        raise ResultValidationError(
            "Manifest acceptance does not match its numeric RMSE threshold."
        )
    return frame.sort_values("seed").reset_index(drop=True)


def write_manifest(frame: pd.DataFrame, directory: str | Path) -> Path:
    """Validate and atomically write a complete manifest."""

    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Validate through the same invariants without requiring an existing file.
    missing = set(MANIFEST_COLUMNS) - set(frame.columns)
    if missing:
        raise ResultValidationError(f"Manifest is missing columns: {sorted(missing)}")
    normalized = frame.loc[:, MANIFEST_COLUMNS].sort_values("seed").reset_index(drop=True)
    if normalized["seed"].duplicated().any():
        raise ResultValidationError("Manifest contains duplicate seeds.")
    computed = normalized["final_rmse"].astype(float) <= normalized["rmse_threshold"].astype(float)
    accepted = normalized["accepted"].astype(str).str.lower().map({"true": True, "false": False})
    if accepted.isna().any() or not np.array_equal(accepted.to_numpy(bool), computed.to_numpy(bool)):
        raise ResultValidationError("Manifest acceptance must match the numeric threshold.")
    path = output_dir / "manifest.csv"
    temporary = output_dir / ".manifest.csv.tmp"
    normalized.to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def record_fit(result: FitResult, directory: str | Path) -> tuple[Path, Path]:
    """Save one fit and upsert its seed in the model manifest."""

    output_dir = Path(directory)
    fit_path = save_fit(result, output_dir)
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.is_file():
        current = read_manifest(output_dir)
        current = current.loc[current["seed"] != result.seed]
    else:
        current = pd.DataFrame(columns=MANIFEST_COLUMNS)
    new_row = pd.DataFrame([manifest_row(result, fit_path.name)])
    updated = new_row if current.empty else pd.concat([current, new_row], ignore_index=True)
    return fit_path, write_manifest(updated, output_dir)


def load_accepted_fits(
    directory: str | Path,
    *,
    expected_model: str | None = None,
    expected_threshold: float | None = None,
    minimum_count: int = 1,
) -> list[FitResult]:
    """Load only numerically accepted fits referenced by a manifest.

    When supplied, ``expected_threshold`` must match every manifest row so that
    selection uses the cutoff defined in ``config.yaml``.
    """

    output_dir = Path(directory)
    manifest = read_manifest(output_dir)
    if expected_model is not None:
        unexpected_models = set(manifest["model"].astype(str)) - {expected_model}
        if unexpected_models:
            raise ResultValidationError(
                f"Manifest contains models other than {expected_model!r}: "
                f"{sorted(unexpected_models)}"
            )
    if expected_threshold is not None:
        threshold = float(expected_threshold)
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("expected_threshold must be finite and positive.")
        matches = np.isclose(
            manifest["rmse_threshold"].to_numpy(float), threshold, rtol=0, atol=1e-12
        )
        if not np.all(matches):
            found = sorted(set(manifest.loc[~matches, "rmse_threshold"].astype(float)))
            raise ResultValidationError(
                f"Manifest RMSE thresholds {found} do not match the configured "
                f"threshold {threshold}."
            )
    accepted_rows = manifest.loc[manifest["accepted"]]
    results: list[FitResult] = []
    for row in accepted_rows.itertuples(index=False):
        result = load_fit(output_dir / row.parameter_file)
        if expected_model is not None and result.model != expected_model:
            raise ResultValidationError(
                f"Expected model {expected_model!r}, found {result.model!r} in {row.parameter_file}."
            )
        if result.seed != int(row.seed):
            raise ResultValidationError(f"Seed mismatch for {row.parameter_file}.")
        if not np.isclose(result.final_rmse, float(row.final_rmse), rtol=0, atol=1e-12):
            raise ResultValidationError(f"RMSE mismatch for {row.parameter_file}.")
        if not np.isclose(result.rmse_threshold, float(row.rmse_threshold), rtol=0, atol=1e-12):
            raise ResultValidationError(f"Threshold mismatch for {row.parameter_file}.")
        if not result.accepted:
            raise ResultValidationError(f"Manifest selected a rejected fit: {row.parameter_file}.")
        results.append(result)
    if len(results) < minimum_count:
        model_text = f" for {expected_model}" if expected_model else ""
        raise ResultValidationError(
            f"Found {len(results)} accepted fits{model_text}; at least {minimum_count} are required."
        )
    return results


def completed_seeds(directory: str | Path) -> set[int]:
    """Return seeds already recorded in a valid manifest, for safe resumption."""

    path = Path(directory) / "manifest.csv"
    if not path.is_file():
        return set()
    return set(read_manifest(directory)["seed"].astype(int))


def parameter_long_table(fits: Sequence[Any]) -> pd.DataFrame:
    """Return fitted independent values in a plot- and table-friendly form."""

    rows: list[dict[str, object]] = []
    for fit in fits:
        estimated_parameters = set(fit.estimated_parameter_names)
        estimated_initials = set(fit.estimated_initial_names)
        for name, value in zip(fit.parameter_names, fit.parameters):
            if name in estimated_parameters:
                rows.append(
                    {
                        "model": fit.model,
                        "fit_id": fit.fit_id,
                        "seed": fit.seed,
                        "parameter_type": "model_parameter",
                        "parameter_name": name,
                        "value": float(value),
                    }
                )
        for name, value in zip(fit.species_names, fit.initial_values):
            if name in estimated_initials:
                rows.append(
                    {
                        "model": fit.model,
                        "fit_id": fit.fit_id,
                        "seed": fit.seed,
                        "parameter_type": "initial_concentration",
                        "parameter_name": name,
                        "value": float(value),
                    }
                )
        for name, value in zip(fit.inhibitor_names, fit.inhibitor_values):
            rows.append(
                {
                    "model": fit.model,
                    "fit_id": fit.fit_id,
                    "seed": fit.seed,
                    "parameter_type": "inhibition_constant",
                    "parameter_name": name,
                    "value": float(value),
                }
            )
        rows.extend(
            [
                {
                    "model": fit.model,
                    "fit_id": fit.fit_id,
                    "seed": fit.seed,
                    "parameter_type": "viability_parameter",
                    "parameter_name": "intercept",
                    "value": float(fit.viability_intercept),
                },
                {
                    "model": fit.model,
                    "fit_id": fit.fit_id,
                    "seed": fit.seed,
                    "parameter_type": "viability_parameter",
                    "parameter_name": "AKT_coefficient",
                    "value": float(fit.akt_coefficient),
                },
                {
                    "model": fit.model,
                    "fit_id": fit.fit_id,
                    "seed": fit.seed,
                    "parameter_type": "viability_parameter",
                    "parameter_name": "ERK_coefficient",
                    "value": float(fit.erk_coefficient),
                },
            ]
        )
    return pd.DataFrame(rows)


def summarize_fit_values(frame: pd.DataFrame, groups: Sequence[str],
                         values: Sequence[str]) -> pd.DataFrame:
    """Use each fit once; export median and the 25th/75th percentiles."""
    if frame.duplicated([*groups, "fit_id"]).any():
        raise ValueError("Duplicate fit entries in mechanistic summary.")
    aggregations = {"n_fits": ("fit_id", "nunique")}
    for value in values:
        aggregations.update({
            f"{value}_n_defined": (value, "count"),
            f"{value}_median": (value, "median"),
            f"{value}_q25": (value, lambda x: x.quantile(.25)),
            f"{value}_q75": (value, lambda x: x.quantile(.75)),
        })
    return frame.groupby(list(groups), as_index=False, sort=False).agg(**aggregations)

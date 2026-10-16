"""Validation and curve preprocessing for the tidy viability dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


DATA_COLUMNS = (
    "drug",
    "with_hrg",
    "with_fixed_lor",
    "variant",
    "concentration",
    "replicate",
    "viability",
)
CONDITION_COLUMNS = ("drug", "with_hrg", "with_fixed_lor", "variant")
ALLOWED_DRUGS = frozenset({"ERL", "SAP", "LOR", "MEKi", "AKTVIII"})
ALLOWED_VARIANTS = frozenset({"V1", "V3"})


class DataValidationError(ValueError):
    """Raised when the viability table violates its documented schema."""


def read_viability_data(path: str | Path) -> pd.DataFrame:
    """Read and validate the viability dataset."""

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Viability data not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    missing = set(DATA_COLUMNS) - set(frame.columns)
    extra = set(frame.columns) - set(DATA_COLUMNS)
    if missing or extra:
        raise DataValidationError(
            f"Unexpected viability-data columns: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    frame = frame.loc[:, DATA_COLUMNS].copy()
    if frame.empty:
        raise DataValidationError("The viability dataset is empty.")
    if frame.isna().any().any():
        columns = frame.columns[frame.isna().any()].tolist()
        raise DataValidationError(f"Missing values are not allowed in columns: {columns}")

    for name in ("with_hrg", "with_fixed_lor"):
        if not pd.api.types.is_bool_dtype(frame[name]):
            raise DataValidationError(f"{name} must contain True or False.")
    for name in ("concentration", "replicate", "viability"):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    frame["drug"] = frame["drug"].astype(str)
    frame["variant"] = frame["variant"].astype(str)

    unknown_drugs = set(frame["drug"]) - ALLOWED_DRUGS
    unknown_variants = set(frame["variant"]) - ALLOWED_VARIANTS
    if unknown_drugs:
        raise DataValidationError(f"Unsupported drugs: {sorted(unknown_drugs)}")
    if unknown_variants:
        raise DataValidationError(f"Unsupported variants: {sorted(unknown_variants)}")

    numeric = frame[["concentration", "replicate", "viability"]].to_numpy(float)
    if not np.all(np.isfinite(numeric)):
        raise DataValidationError("Concentration, replicate, and viability must be finite.")
    if (frame["concentration"] < 0).any():
        raise DataValidationError("Drug concentrations cannot be negative.")
    replicate = frame["replicate"].to_numpy(float)
    if np.any(replicate < 1) or np.any(replicate != np.floor(replicate)):
        raise DataValidationError("Replicate identifiers must be positive integers.")
    frame["replicate"] = frame["replicate"].astype(int)

    key = [*CONDITION_COLUMNS, "concentration", "replicate"]
    duplicates = frame.duplicated(key, keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, key].head().to_dict("records")
        raise DataValidationError(f"Duplicate condition/replicate keys: {examples}")
    if ((frame["drug"] == "LOR") & frame["with_fixed_lor"]).any():
        raise DataValidationError(
            "Rows with drug=LOR use concentration directly and cannot set with_fixed_lor."
        )

    return frame.sort_values(
        [*CONDITION_COLUMNS, "concentration", "replicate"],
        kind="stable",
    ).reset_index(drop=True)


def logistic_response(
    concentration: np.ndarray | Iterable[float],
    upper: float,
    slope: float,
    midpoint: float,
) -> np.ndarray:
    """Evaluate the decreasing three-parameter logistic curve in log-dose space."""

    values = np.asarray(concentration, dtype=float)
    if upper < 0 or slope > 0 or midpoint <= 0:
        raise ValueError("Logistic parameters require upper>=0, slope<=0, midpoint>0.")
    response = np.full(values.shape, float(upper), dtype=float)
    positive = values > 0
    response[positive] = upper / (
        1.0
        + np.exp(
            -slope * (np.log10(values[positive]) - np.log10(midpoint))
        )
    )
    return response


def _fit_curve(group: pd.DataFrame) -> tuple[float, float, float]:
    positive = group.loc[group["concentration"] > 0]
    if positive.empty:
        raise DataValidationError("A dose-response curve needs a positive concentration.")
    first_concentration = float(positive["concentration"].min())
    initial_upper = float(
        positive.loc[positive["concentration"] == first_concentration, "viability"].mean()
    )

    concentrations = positive["concentration"].to_numpy(float)
    observations = positive["viability"].to_numpy(float)

    def objective(parameters: np.ndarray) -> float:
        upper, slope, midpoint = (float(item) for item in parameters)
        predicted = logistic_response(concentrations, upper, slope, midpoint)
        return float(np.mean(np.abs(predicted - observations)))

    with warnings.catch_warnings():
        # SLSQP may briefly propose an out-of-bounds point and then clips it;
        # this is expected behavior rather than a failed curve fit.
        warnings.filterwarnings(
            "ignore",
            message="Values in x were outside bounds during a minimize step.*",
            category=RuntimeWarning,
        )
        result = minimize(
            objective,
            x0=np.array([initial_upper, -5.0, 10.0]),
            method="SLSQP",
            bounds=((0.0, None), (None, 0.0), (1e-10, None)),
        )
    parameters = np.asarray(result.x, dtype=float)
    if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
        raise DataValidationError("Logistic preprocessing produced invalid parameters.")
    return float(parameters[0]), float(parameters[1]), float(parameters[2])


def preprocess_viability_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit and normalize each dose-response curve.

    The returned table has one row per measured concentration. Replicates are
    retained through their normalized mean, sample standard deviation, and
    count, while ``target_viability`` is the fitted value used for estimation.
    """

    missing = set(DATA_COLUMNS) - set(frame.columns)
    if missing:
        raise DataValidationError(f"Input frame is missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for condition, group in frame.groupby(list(CONDITION_COLUMNS), sort=False):
        group = group.sort_values(["concentration", "replicate"], kind="stable")
        upper, slope, midpoint = _fit_curve(group)
        if upper <= 0:
            raise DataValidationError(f"Curve {condition} has a non-positive fitted upper value.")
        for concentration, replicates in group.groupby("concentration", sort=True):
            scaled = replicates["viability"].to_numpy(float) / upper * 100.0
            target = float(logistic_response(np.array([concentration]), 100.0, slope, midpoint)[0])
            rows.append(
                {
                    **dict(zip(CONDITION_COLUMNS, condition)),
                    "concentration": float(concentration),
                    "target_viability": target,
                    "raw_mean": float(np.mean(scaled)),
                    "raw_std": float(np.std(scaled, ddof=1)) if len(scaled) > 1 else 0.0,
                    "replicate_count": int(len(scaled)),
                    "fitted_raw_upper": upper,
                    "fitted_slope": slope,
                    "fitted_midpoint": midpoint,
                }
            )
    return pd.DataFrame(rows).sort_values(
        [*CONDITION_COLUMNS, "concentration"], kind="stable"
    ).reset_index(drop=True)


def load_training_data(path: str | Path) -> pd.DataFrame:
    """Validate the tidy input and return its preprocessed estimation targets."""

    return preprocess_viability_data(read_viability_data(path))


def estimation_targets(processed: pd.DataFrame) -> pd.DataFrame:
    """Return positive-concentration targets in deterministic simulation order."""

    required = set(CONDITION_COLUMNS) | {"concentration", "target_viability"}
    missing = required - set(processed.columns)
    if missing:
        raise DataValidationError(f"Processed data is missing columns: {sorted(missing)}")
    return processed.loc[processed["concentration"] > 0].reset_index(drop=True).copy()

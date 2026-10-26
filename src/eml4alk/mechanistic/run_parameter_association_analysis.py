#!/usr/bin/env python3
"""Step 5A: fitted-variable associations with model-derived outputs.

This analysis joins the 80 source-defined calibration variables from each of
the 42 accepted fits to fit-level reaction traffic, local reaction control,
selected strong reaction responses, nonlinearity, and viability outputs from
Steps 2--4B. It performs no ODE solves and does not extend the model.

Spearman rank correlation is the primary association measure. Leave-one-fit-
out stability is calculated for every variable--metric pair. Paired bootstrap
intervals are calculated for the strongest associations within each metric.
Associations are descriptive properties of the accepted calibration ensemble;
they are not parameter sensitivities, variance contributions, identifiability
proofs, or evidence of experimental causality.
"""

from __future__ import annotations

from .figures import save_figure as export_figure
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ..publication_style import configure_publication_style as configure_arial

configure_arial()

from .run_baseline_ensemble import (  # noqa: E402
    EXPECTED_FITS,
    AcceptedFit,
    load_accepted_fits,
)
from .run_strong_reaction_inhibition_analysis import (  # noqa: E402
    SELECTED_REACTIONS,
)
from .model_access import N_CALIBRATION_VARIABLES
from .paths import (  # noqa: E402
    BASELINE_ENSEMBLE_OUTPUT,
    MODEL_DICTIONARY_OUTPUT,
    PARAMETER_ASSOCIATION_OUTPUT,
    REACTION_CONTROL_OUTPUT,
    REACTION_FLUX_OUTPUT,
    STRONG_REACTION_INHIBITION_OUTPUT,
    ensure_output_directories,
)


CONTROL_CONDITIONS = ("untreated", "alk_inhibition_80")
VARIANTS = ("V1", "V3")
PAIRED_VARIANT = "V3_minus_V1"
MINIMUM_CORRELATION_FITS = 5
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_TOP_PER_METRIC = 5
RANDOM_SEED = 20260901

# These reaction--output pairs come only from the source-defined mechanisms
# selected and interpreted in Steps 4A--4B. No new pathway edge is introduced.
TARGET_OUTPUTS: dict[int, tuple[str, ...]] = {
    20: ("total_pALK", "pAKT", "PIP3"),
    23: ("total_pALK", "pERK"),
    32: ("pERK",),
    37: ("pERK",),
    39: ("pERK",),
    42: ("pAKT", "PIP3"),
    44: ("pAKT",),
}

FAMILY_ORDER = (
    "traffic",
    "local_control",
    "strong_control",
    "nonlinearity",
    "local_viability",
    "strong_viability",
    "baseline_viability",
)
FAMILY_LABELS = {
    "traffic": "Traffic",
    "local_control": "Local control",
    "strong_control": "Strong control",
    "nonlinearity": "Nonlinearity",
    "local_viability": "Local viability",
    "strong_viability": "Strong viability",
    "baseline_viability": "ALK-inhibition viability",
}
FAMILY_COLORS = {
    "traffic": "#4c78a8",
    "local_control": "#f58518",
    "strong_control": "#e45756",
    "nonlinearity": "#b279a2",
    "local_viability": "#72b7b2",
    "strong_viability": "#54a24b",
    "baseline_viability": "#9d755d",
}
VIABILITY_FAMILIES = {
    "local_viability",
    "strong_viability",
    "baseline_viability",
}

ROBUST_ABSOLUTE_RHO = 0.5
ROBUST_LOO_DIRECTION_FRACTION = 0.9
ROBUST_WITHIN_FAMILY_Q = 0.05
EQUATION_RELEVANT_RELATIONSHIPS = {
    "direct_rate_law_parameter",
    "variant_specific_direct_rate_law_parameter",
    "estimated_initial_condition_input",
    "indirect_network_or_cross_fit_covariance",
}
DIRECT_RATE_RELATIONSHIPS = {
    "direct_rate_law_parameter",
    "variant_specific_direct_rate_law_parameter",
}
UNUSED_RELATIONSHIPS = {
    "not_used_in_current_virtual_inhibition_metrics",
    "not_used_in_signalling_or_traffic_metric",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-fits",
        type=int,
        default=None,
        help=(
            "Development-only fit limit (minimum 5). Omit for the 42-fit "
            "scientific run. Limited runs write to a separate directory."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="Paired rank-bootstrap resamples for top associations (default: 1000).",
    )
    parser.add_argument(
        "--bootstrap-top-per-metric",
        type=int,
        default=DEFAULT_BOOTSTRAP_TOP_PER_METRIC,
        help="Number of strongest absolute associations bootstrapped per metric.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def load_source_catalogs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calibration = pd.read_csv(
        require_file(
            MODEL_DICTIONARY_OUTPUT / "calibration_variable_catalog.csv",
            "Step 1 calibration-variable catalogue",
        )
    )
    parameter_catalog = pd.read_csv(
        require_file(
            MODEL_DICTIONARY_OUTPUT / "parameter_catalog.csv",
            "Step 1 parameter catalogue",
        )
    )
    species_catalog = pd.read_csv(
        require_file(
            MODEL_DICTIONARY_OUTPUT / "species_catalog.csv",
            "Step 1 species catalogue",
        )
    )
    parameter_reaction = pd.read_csv(
        require_file(
            MODEL_DICTIONARY_OUTPUT / "parameter_reaction_map.csv",
            "Step 1 parameter--reaction map",
        )
    )

    if (
        len(calibration) != N_CALIBRATION_VARIABLES
        or calibration["variable"].duplicated().any()
    ):
        raise ValueError("Expected 80 unique source-defined calibration variables.")
    expected_types = {
        "ODE kinetic parameter": 57,
        "initial concentration": 16,
        "drug-effect constant": 5,
        "linear viability coefficient": 2,
    }
    observed_types = calibration.groupby("variable_type").size().to_dict()
    if observed_types != expected_types:
        raise ValueError(
            f"Unexpected calibration-variable composition: {observed_types}."
        )

    reaction_ids = (
        parameter_reaction.groupby("parameter")["reaction_id"]
        .apply(
            lambda values: ";".join(str(int(value)) for value in sorted(set(values)))
        )
        .to_dict()
    )
    calibration = calibration.copy()
    calibration.insert(0, "variable_order", np.arange(len(calibration), dtype=int))
    calibration["direct_reaction_ids"] = (
        calibration["variable"].map(reaction_ids).fillna("")
    )

    def display_label(row: pd.Series) -> str:
        if row["variable_type"] == "initial concentration":
            return f"{row['variable']}(0)"
        if row["variable"] == "b":
            return "b_pAKT"
        if row["variable"] == "c":
            return "c_pERK"
        return str(row["variable"])

    calibration["variable_label"] = calibration.apply(display_label, axis=1)
    return calibration, parameter_catalog, species_catalog


def load_fitted_variable_matrix(
    fits: list[AcceptedFit],
    calibration: pd.DataFrame,
    parameter_catalog: pd.DataFrame,
    species_catalog: pd.DataFrame,
) -> pd.DataFrame:
    """Load exactly the 80 variables named by the Step 1 catalogue."""

    parameter_index = parameter_catalog.set_index("parameter")[
        "parameter_index"
    ].to_dict()
    species_index = species_catalog.set_index("species")["species_index"].to_dict()
    drug_variables = calibration.loc[
        calibration["variable_type"] == "drug-effect constant", "variable"
    ].tolist()
    if len(drug_variables) != 5:
        raise ValueError("Expected five ordered drug-effect variables.")

    rows: list[dict[str, object]] = []
    for fit in fits:
        source_lookup = fit.inhibitors
        inhibitor_lookup = {
            variable: float(source_lookup[variable.removeprefix("inh_")])
            for variable in drug_variables
        }
        if set(source_lookup) != {
            variable.removeprefix("inh_") for variable in drug_variables
        } or not np.all(np.isfinite(list(inhibitor_lookup.values()))):
            raise ValueError(
                f"{fit.fit_id}: incomplete inhibitor parameter dictionary."
            )

        row: dict[str, object] = {"fit_id": fit.fit_id}
        for item in calibration.itertuples(index=False):
            if item.variable_type == "ODE kinetic parameter":
                value = fit.parameters[int(parameter_index[item.variable])]
            elif item.variable_type == "initial concentration":
                value = fit.initial_values[int(species_index[item.variable])]
            elif item.variable_type == "drug-effect constant":
                value = inhibitor_lookup[item.variable]
            elif item.variable_type == "linear viability coefficient":
                value = fit.b_pakt if item.variable == "b" else fit.c_perk
            else:
                raise ValueError(
                    f"Unsupported fitted-variable type: {item.variable_type}"
                )
            row[item.variable] = float(value)
        rows.append(row)

    matrix = pd.DataFrame(rows)
    expected_columns = ["fit_id", *calibration["variable"].tolist()]
    if matrix.columns.tolist() != expected_columns:
        raise ValueError("Fitted-variable matrix does not follow catalogue order.")
    values = matrix.drop(columns="fit_id").to_numpy(float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Fitted-variable matrix contains non-finite values.")
    if np.any(np.ptp(values, axis=0) == 0.0):
        constant = calibration.loc[np.ptp(values, axis=0) == 0.0, "variable"].tolist()
        raise ValueError(
            f"Calibration variables are constant across selected fits: {constant}"
        )
    return matrix


def metric_id(
    family: str,
    kind: str,
    reaction_id: int,
    observable: str,
    variant: str,
    condition: str,
) -> str:
    return "|".join((family, kind, f"R{reaction_id}", observable, variant, condition))


def metric_label(
    family: str,
    reaction_id: int,
    observable: str,
    variant: str,
    condition: str,
) -> str:
    context = "Untreated" if condition == "untreated" else "ALK inhibition 80%"
    variant_label = "V3−V1" if variant == PAIRED_VARIANT else variant
    observable_label = "pALK" if observable == "total_pALK" else observable
    if family == "traffic":
        base = f"R{reaction_id} traffic"
    elif family == "local_control":
        base = f"R{reaction_id}→{observable_label} local control"
    elif family == "strong_control":
        base = f"R{reaction_id}→{observable_label} strong control"
    elif family == "nonlinearity":
        base = f"R{reaction_id}→{observable_label} nonlinearity"
    elif family == "local_viability":
        base = f"R{reaction_id} local Δviability"
    elif family == "strong_viability":
        base = f"R{reaction_id} strong Δviability"
    elif family == "baseline_viability":
        base = "Viability under 80% ALK inhibition"
    else:
        base = family
    return f"{base} | {variant_label} | {context}"


def add_metric_frame(
    collection: list[pd.DataFrame],
    frame: pd.DataFrame,
    value_column: str,
    family: str,
    kind: str,
    observable: str,
    units: str,
) -> None:
    subset = frame[
        ["fit_id", "variant", "condition", "reaction_id", value_column]
    ].copy()
    subset = subset.rename(columns={value_column: "value"})
    subset["metric_family"] = family
    subset["metric_kind"] = kind
    subset["observable"] = observable
    subset["units"] = units
    collection.append(subset)


def add_paired_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add V3-minus-V1 values within fit for every unpaired metric."""

    keys = [
        "fit_id",
        "metric_family",
        "metric_kind",
        "reaction_id",
        "observable",
        "condition",
        "units",
    ]
    wide = metrics.pivot(index=keys, columns="variant", values="value")
    if not all(variant in wide.columns for variant in VARIANTS):
        raise ValueError("A metric is missing V1 or V3 values required for pairing.")
    paired = (wide["V3"] - wide["V1"]).rename("value").reset_index()
    paired["variant"] = PAIRED_VARIANT
    combined = pd.concat([metrics, paired[metrics.columns]], ignore_index=True)
    return combined


def load_analysis_metrics(fit_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble source-grounded fit-level metrics from Steps 2--4B."""

    metric_frames: list[pd.DataFrame] = []

    flux = pd.read_csv(
        require_file(
            REACTION_FLUX_OUTPUT / "integrated_reaction_flux_by_fit.csv.gz",
            "Step 3 fit-level flux table",
        )
    )
    flux = flux[
        flux["fit_id"].isin(fit_ids)
        & flux["reaction_id"].isin(SELECTED_REACTIONS)
        & flux["variant"].isin(VARIANTS)
        & flux["condition"].isin(CONTROL_CONDITIONS)
    ]
    add_metric_frame(
        metric_frames,
        flux,
        "integrated_absolute_net_activity",
        "traffic",
        "integrated_absolute_net_activity",
        "reaction_activity",
        "effective integrated model activity",
    )

    local = pd.read_csv(
        require_file(
            REACTION_CONTROL_OUTPUT / "reaction_control_by_fit.csv.gz",
            "Step 4A fit-level control table",
        )
    )
    local = local[
        local["fit_id"].isin(fit_ids)
        & local["reaction_id"].isin(SELECTED_REACTIONS)
        & local["variant"].isin(VARIANTS)
        & local["condition"].isin(CONTROL_CONDITIONS)
    ]
    for reaction_id, observables in TARGET_OUTPUTS.items():
        reaction = local[local["reaction_id"] == reaction_id]
        for observable in observables:
            add_metric_frame(
                metric_frames,
                reaction,
                f"log_control_coefficient_{observable}",
                "local_control",
                "log_response_scale_0.9",
                observable,
                "dimensionless logarithmic response coefficient",
            )
    add_metric_frame(
        metric_frames,
        local,
        "delta_viability_percentage_points",
        "local_viability",
        "viability_change_scale_0.9",
        "viability",
        "unbounded viability-score percentage points",
    )

    strong = pd.read_csv(
        require_file(
            STRONG_REACTION_INHIBITION_OUTPUT / "local_vs_strong_by_fit.csv.gz",
            "Step 4B fit-level local/strong table",
        )
    )
    strong = strong[
        strong["fit_id"].isin(fit_ids)
        & strong["reaction_id"].isin(SELECTED_REACTIONS)
        & strong["variant"].isin(VARIANTS)
        & strong["condition"].isin(CONTROL_CONDITIONS)
    ]
    for reaction_id, observables in TARGET_OUTPUTS.items():
        reaction = strong[strong["reaction_id"] == reaction_id]
        for observable in observables:
            add_metric_frame(
                metric_frames,
                reaction,
                f"strong_log_response_{observable}",
                "strong_control",
                "log_response_scale_0.2",
                observable,
                "dimensionless logarithmic response coefficient",
            )
            add_metric_frame(
                metric_frames,
                reaction,
                f"nonlinearity_log_residual_{observable}",
                "nonlinearity",
                "log_actual_over_local_prediction",
                observable,
                "dimensionless log residual",
            )
    add_metric_frame(
        metric_frames,
        strong,
        "strong_delta_viability_percentage_points",
        "strong_viability",
        "viability_change_scale_0.2",
        "viability",
        "unbounded viability-score percentage points",
    )

    viability = pd.read_csv(
        require_file(
            BASELINE_ENSEMBLE_OUTPUT / "viability_by_fit.csv",
            "Step 2 fit-level viability table",
        )
    )
    viability = viability[
        viability["fit_id"].isin(fit_ids)
        & viability["variant"].isin(VARIANTS)
        & (viability["condition"] == "alk_inhibition_80")
        & (viability["normalization"] == "untreated")
    ][["fit_id", "variant", "condition", "viability_percent"]].copy()
    viability["reaction_id"] = 0
    add_metric_frame(
        metric_frames,
        viability,
        "viability_percent",
        "baseline_viability",
        "viability_under_alk_inhibition_80",
        "viability",
        "unbounded normalized viability score",
    )

    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics["reaction_id"] = metrics["reaction_id"].astype(int)
    # Three reaction-level families, three selected-output families, and
    # one ALK80 baseline metric per variant. Derive counts from surviving IDs.
    expected_nonpaired_per_fit = len(VARIANTS) * len(CONTROL_CONDITIONS) * (
        3 * len(SELECTED_REACTIONS) + 3 * sum(map(len, TARGET_OUTPUTS.values()))
    ) + len(VARIANTS)
    if len(metrics) != len(fit_ids) * expected_nonpaired_per_fit:
        raise ValueError(
            f"Expected {expected_nonpaired_per_fit} nonpaired metrics per fit, "
            f"found {len(metrics) / len(fit_ids):.1f}."
        )
    metrics = add_paired_metrics(metrics)
    metrics["metric_id"] = [
        metric_id(
            row.metric_family,
            row.metric_kind,
            int(row.reaction_id),
            row.observable,
            row.variant,
            row.condition,
        )
        for row in metrics.itertuples(index=False)
    ]
    metrics["metric_label"] = [
        metric_label(
            row.metric_family,
            int(row.reaction_id),
            row.observable,
            row.variant,
            row.condition,
        )
        for row in metrics.itertuples(index=False)
    ]

    metric_keys = ["fit_id", "metric_id"]
    if metrics.duplicated(metric_keys).any():
        raise ValueError("Duplicate fit-level metric identifiers were generated.")
    values = metrics["value"].to_numpy(float)
    if not np.all(np.isfinite(values)):
        bad = metrics.loc[~np.isfinite(values), "metric_id"].drop_duplicates().tolist()
        raise ValueError(f"Non-finite analysis metrics encountered: {bad[:10]}")

    catalogue_columns = [
        "metric_id",
        "metric_label",
        "metric_family",
        "metric_kind",
        "reaction_id",
        "observable",
        "variant",
        "condition",
        "units",
    ]
    catalogue = metrics[catalogue_columns].drop_duplicates("metric_id").copy()
    family_rank = {name: index for index, name in enumerate(FAMILY_ORDER)}
    variant_rank = {"V1": 0, "V3": 1, PAIRED_VARIANT: 2}
    condition_rank = {"untreated": 0, "alk_inhibition_80": 1}
    catalogue["_family_rank"] = catalogue["metric_family"].map(family_rank)
    catalogue["_condition_rank"] = catalogue["condition"].map(condition_rank)
    catalogue["_variant_rank"] = catalogue["variant"].map(variant_rank)
    catalogue = catalogue.sort_values(
        [
            "_family_rank",
            "_condition_rank",
            "reaction_id",
            "observable",
            "_variant_rank",
        ],
        kind="stable",
    ).drop(columns=["_family_rank", "_condition_rank", "_variant_rank"])
    catalogue.insert(0, "metric_order", np.arange(len(catalogue), dtype=int))

    expected_metric_count = (
        expected_nonpaired_per_fit // len(VARIANTS) * (len(VARIANTS) + 1)
    )
    if len(catalogue) != expected_metric_count:
        raise ValueError(
            f"Expected {expected_metric_count} unique metrics, found {len(catalogue)}."
        )
    expected_rows = len(fit_ids) * expected_metric_count
    if len(metrics) != expected_rows:
        raise ValueError(f"Expected {expected_rows} metric rows, found {len(metrics)}.")

    metrics = metrics.merge(
        catalogue[["metric_id", "metric_order"]],
        on="metric_id",
        how="left",
        validate="many_to_one",
    ).sort_values(["fit_id", "metric_order"], kind="stable")
    return metrics.reset_index(drop=True), catalogue.reset_index(drop=True)


def standardized_ranks(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ranks = rankdata(values, axis=0, method="average")
    centered = ranks - ranks.mean(axis=0, keepdims=True)
    norm = np.sqrt(np.sum(centered**2, axis=0))
    valid = norm > 0.0
    standardized = np.full_like(centered, np.nan, dtype=float)
    standardized[:, valid] = centered[:, valid] / norm[valid]
    return standardized, valid


def rank_correlation_matrix(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rank, x_valid = standardized_ranks(x)
    y_rank, y_valid = standardized_ranks(y)
    correlation = x_rank.T @ y_rank
    correlation[~x_valid, :] = np.nan
    correlation[:, ~y_valid] = np.nan
    return correlation, x_valid, y_valid


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(p_values))
    if len(finite_indices) == 0:
        return adjusted
    values = p_values[finite_indices]
    order = np.argsort(values)
    ranked = values[order]
    raw = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)
    adjusted[finite_indices[order]] = monotone
    return adjusted


def calculate_associations(
    fitted_variables: pd.DataFrame,
    variable_catalogue: pd.DataFrame,
    metrics: pd.DataFrame,
    metric_catalogue: pd.DataFrame,
    bootstrap_resamples: int,
    bootstrap_top_per_metric: int,
) -> pd.DataFrame:
    fit_ids = fitted_variables["fit_id"].tolist()
    variable_names = variable_catalogue["variable"].tolist()
    metric_ids = metric_catalogue["metric_id"].tolist()

    metric_wide = metrics.pivot(index="fit_id", columns="metric_id", values="value")
    metric_wide = metric_wide.reindex(index=fit_ids, columns=metric_ids)
    x = fitted_variables[variable_names].to_numpy(float)
    y = metric_wide.to_numpy(float)
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("Association matrices contain non-finite values.")

    rho, x_valid, y_valid = rank_correlation_matrix(x, y)
    if not np.all(x_valid) or not np.all(y_valid):
        bad_variables = np.asarray(variable_names)[~x_valid].tolist()
        bad_metrics = np.asarray(metric_ids)[~y_valid].tolist()
        raise ValueError(
            f"Constant rank columns; variables={bad_variables}, metrics={bad_metrics}."
        )

    n = len(fit_ids)
    clipped = np.clip(rho, -1.0, 1.0)
    denominator = np.maximum(1.0 - clipped**2, np.finfo(float).tiny)
    t_stat = clipped * np.sqrt((n - 2) / denominator)
    p_value = 2.0 * student_t.sf(np.abs(t_stat), df=n - 2)
    p_value[np.isclose(np.abs(clipped), 1.0)] = 0.0

    loo = np.empty((n, len(variable_names), len(metric_ids)), dtype=float)
    for omitted in range(n):
        keep = np.arange(n) != omitted
        loo[omitted], _, _ = rank_correlation_matrix(x[keep], y[keep])
    full_sign = np.sign(rho)
    loo_sign_fraction = np.mean(np.sign(loo) == full_sign[None, :, :], axis=0)

    associations = pd.DataFrame(
        {
            "variable": np.repeat(variable_names, len(metric_ids)),
            "metric_id": np.tile(metric_ids, len(variable_names)),
            "n_fits": n,
            "spearman_rho": rho.ravel(),
            "absolute_spearman_rho": np.abs(rho).ravel(),
            "spearman_asymptotic_p_value": p_value.ravel(),
            "loo_spearman_median": np.median(loo, axis=0).ravel(),
            "loo_spearman_minimum": np.min(loo, axis=0).ravel(),
            "loo_spearman_maximum": np.max(loo, axis=0).ravel(),
            "loo_same_direction_fraction": loo_sign_fraction.ravel(),
            "loo_direction_unanimous": (loo_sign_fraction == 1.0).ravel(),
        }
    )
    associations["association_direction"] = np.select(
        [associations["spearman_rho"] > 0.0, associations["spearman_rho"] < 0.0],
        ["positive", "negative"],
        default="zero",
    )
    associations["stable_score"] = (
        associations["absolute_spearman_rho"]
        * associations["loo_same_direction_fraction"]
    )
    associations["rank_absolute_within_metric"] = associations.groupby(
        "metric_id", sort=False
    )["absolute_spearman_rho"].rank(method="first", ascending=False)

    associations["q_value_global"] = benjamini_hochberg(
        associations["spearman_asymptotic_p_value"].to_numpy(float)
    )
    associations = associations.merge(
        variable_catalogue,
        on="variable",
        how="left",
        validate="many_to_one",
    ).merge(
        metric_catalogue,
        on="metric_id",
        how="left",
        validate="many_to_one",
        suffixes=("_variable", "_metric"),
    )
    associations["q_value_within_family"] = np.nan
    for _family, indices in associations.groupby(
        "metric_family", sort=False
    ).groups.items():
        associations.loc[indices, "q_value_within_family"] = benjamini_hochberg(
            associations.loc[indices, "spearman_asymptotic_p_value"].to_numpy(float)
        )

    associations["relationship_to_metric"] = associations.apply(
        classify_relationship, axis=1
    )
    associations["bootstrap_rank_pair_ci_low"] = np.nan
    associations["bootstrap_rank_pair_ci_high"] = np.nan
    associations["bootstrap_rank_pair_median"] = np.nan
    associations["bootstrap_same_direction_fraction"] = np.nan
    associations["bootstrap_n_finite"] = 0

    if bootstrap_resamples > 0 and bootstrap_top_per_metric > 0:
        add_top_bootstrap_intervals(
            associations,
            x,
            y,
            variable_names,
            metric_ids,
            bootstrap_resamples,
            bootstrap_top_per_metric,
        )

    associations = associations.sort_values(
        ["metric_order", "rank_absolute_within_metric"], kind="stable"
    ).reset_index(drop=True)
    return associations


def classify_relationship(row: pd.Series) -> str:
    variable_type = row["variable_type"]
    family = row["metric_family"]
    reaction_id = int(row["reaction_id"])
    variant = row["variant"]
    variable = row["variable"]

    if variable_type == "drug-effect constant":
        return "not_used_in_current_virtual_inhibition_metrics"
    if variable_type == "linear viability coefficient":
        if family in VIABILITY_FAMILIES:
            return "direct_viability_readout_coefficient"
        return "not_used_in_signalling_or_traffic_metric"
    if variable_type == "initial concentration":
        return "estimated_initial_condition_input"
    if variable_type != "ODE kinetic parameter":
        return "unclassified"

    direct_ids = {
        int(token)
        for token in str(row["direct_reaction_ids"]).split(";")
        if token and token != "nan"
    }
    if reaction_id not in direct_ids:
        return "indirect_network_or_cross_fit_covariance"

    variant_specific = {
        "k20_V1": "V1",
        "k20_V3": "V3",
        "k23_V1": "V1",
        "k23_V3": "V3",
    }
    if variable in variant_specific:
        if variant == PAIRED_VARIANT:
            return "variant_specific_direct_rate_law_parameter"
        if variant != variant_specific[variable]:
            return "direct_rate_law_parameter_inactive_in_this_variant"
    return "direct_rate_law_parameter"


def add_top_bootstrap_intervals(
    associations: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    variable_names: list[str],
    metric_ids: list[str],
    n_resamples: int,
    top_per_metric: int,
) -> None:
    """Bootstrap Pearson correlation of full-sample rank pairs.

    Spearman rho is Pearson correlation of ranks. We resample the paired
    full-sample ranks to quantify finite-ensemble stability without treating
    the bootstrap as a new calibrated parameter population.
    """

    rng = np.random.default_rng(RANDOM_SEED)
    n = x.shape[0]
    sample_indices = rng.integers(0, n, size=(n_resamples, n))
    x_ranks = rankdata(x, axis=0, method="average")
    y_ranks = rankdata(y, axis=0, method="average")
    variable_lookup = {name: index for index, name in enumerate(variable_names)}
    metric_lookup = {name: index for index, name in enumerate(metric_ids)}

    selected = associations[
        associations["rank_absolute_within_metric"] <= top_per_metric
    ]
    for metric_name, group in selected.groupby("metric_id", sort=False):
        metric_index = metric_lookup[metric_name]
        variable_indices = np.array(
            [variable_lookup[name] for name in group["variable"]], dtype=int
        )
        xb = x_ranks[sample_indices][:, :, variable_indices]
        yb = y_ranks[sample_indices, metric_index]
        xb = xb - xb.mean(axis=1, keepdims=True)
        yb = yb - yb.mean(axis=1, keepdims=True)
        numerator = np.sum(xb * yb[:, :, None], axis=1)
        denominator = np.sqrt(np.sum(xb**2, axis=1) * np.sum(yb**2, axis=1)[:, None])
        bootstrap = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0.0,
        )
        for column_index, association_index in enumerate(group.index):
            values = bootstrap[:, column_index]
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            full_sign = np.sign(associations.at[association_index, "spearman_rho"])
            associations.at[association_index, "bootstrap_rank_pair_ci_low"] = (
                np.quantile(values, 0.025)
            )
            associations.at[association_index, "bootstrap_rank_pair_ci_high"] = (
                np.quantile(values, 0.975)
            )
            associations.at[association_index, "bootstrap_rank_pair_median"] = (
                np.median(values)
            )
            associations.at[association_index, "bootstrap_same_direction_fraction"] = (
                np.mean(np.sign(values) == full_sign)
            )
            associations.at[association_index, "bootstrap_n_finite"] = len(values)


def build_family_summary(associations: pd.DataFrame) -> pd.DataFrame:
    indices = associations.groupby(["variable", "metric_family"], sort=False)[
        "stable_score"
    ].idxmax()
    strongest = associations.loc[indices].copy()
    counts = (
        associations.assign(
            abs_rho_ge_0_5=associations["absolute_spearman_rho"] >= 0.5,
            loo_ge_0_9=associations["loo_same_direction_fraction"] >= 0.9,
            q_within_family_lt_0_05=associations["q_value_within_family"] < 0.05,
        )
        .groupby(["variable", "metric_family"], sort=False)
        .agg(
            n_metrics=("metric_id", "size"),
            n_abs_rho_ge_0_5=("abs_rho_ge_0_5", "sum"),
            n_loo_direction_ge_0_9=("loo_ge_0_9", "sum"),
            n_q_within_family_lt_0_05=("q_within_family_lt_0_05", "sum"),
            median_absolute_rho=("absolute_spearman_rho", "median"),
        )
        .reset_index()
    )
    columns = [
        "variable",
        "variable_label",
        "variable_type",
        "metric_family",
        "metric_id",
        "metric_label",
        "spearman_rho",
        "absolute_spearman_rho",
        "loo_same_direction_fraction",
        "stable_score",
        "relationship_to_metric",
    ]
    strongest = strongest[columns].rename(
        columns={
            "metric_id": "strongest_metric_id",
            "metric_label": "strongest_metric_label",
            "spearman_rho": "strongest_spearman_rho",
            "absolute_spearman_rho": "strongest_absolute_spearman_rho",
            "loo_same_direction_fraction": "strongest_loo_same_direction_fraction",
            "stable_score": "strongest_stable_score",
            "relationship_to_metric": "strongest_relationship_to_metric",
        }
    )
    return strongest.merge(
        counts, on=["variable", "metric_family"], how="left", validate="one_to_one"
    ).sort_values(["metric_family", "strongest_stable_score"], ascending=[True, False])


def add_robustness_flags(associations: pd.DataFrame) -> pd.DataFrame:
    """Apply one explicit evidence filter without deleting the raw catalogue.

    Bootstrap intervals exist only for the strongest associations within each
    metric. Consequently, an association must have a populated interval that
    excludes zero to enter the compact summaries. The complete association
    table remains the audit source for every omitted pair.
    """

    flagged = associations.copy()
    ci_excludes_zero = (
        (flagged["bootstrap_rank_pair_ci_low"] > 0.0)
        & (flagged["bootstrap_rank_pair_ci_high"] > 0.0)
    ) | (
        (flagged["bootstrap_rank_pair_ci_low"] < 0.0)
        & (flagged["bootstrap_rank_pair_ci_high"] < 0.0)
    )
    flagged["passes_absolute_rho_threshold"] = (
        flagged["absolute_spearman_rho"] >= ROBUST_ABSOLUTE_RHO
    )
    flagged["passes_loo_direction_threshold"] = (
        flagged["loo_same_direction_fraction"] >= ROBUST_LOO_DIRECTION_FRACTION
    )
    flagged["passes_within_family_q_threshold"] = (
        flagged["q_value_within_family"] < ROBUST_WITHIN_FAMILY_Q
    )
    flagged["bootstrap_ci_excludes_zero"] = ci_excludes_zero
    flagged["passes_compact_summary_filter"] = (
        flagged["passes_absolute_rho_threshold"]
        & flagged["passes_loo_direction_threshold"]
        & flagged["passes_within_family_q_threshold"]
        & flagged["bootstrap_ci_excludes_zero"]
    )
    flagged["equation_relevant_for_compact_summary"] = flagged[
        "relationship_to_metric"
    ].isin(EQUATION_RELEVANT_RELATIONSHIPS)
    return flagged


def build_compact_summary_tables(
    associations: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    robust = associations[associations["passes_compact_summary_filter"]].copy()
    relevant = robust[robust["equation_relevant_for_compact_summary"]].copy()
    paired = relevant[
        (relevant["variant"] == PAIRED_VARIANT) & (relevant["condition"] == "untreated")
    ].copy()
    direct = relevant[
        relevant["relationship_to_metric"].isin(DIRECT_RATE_RELATIONSHIPS)
    ].copy()
    initial = relevant[
        relevant["relationship_to_metric"] == "estimated_initial_condition_input"
    ].copy()
    unused = robust[robust["relationship_to_metric"].isin(UNUSED_RELATIONSHIPS)].copy()

    family_rank = {name: index for index, name in enumerate(FAMILY_ORDER)}
    for frame in (robust, relevant, paired, direct, initial, unused):
        frame["_family_rank"] = frame["metric_family"].map(family_rank)
        frame.sort_values(
            ["_family_rank", "absolute_spearman_rho"],
            ascending=[True, False],
            inplace=True,
            kind="stable",
        )
        frame.drop(columns="_family_rank", inplace=True)

    initial_summary = (
        initial.groupby(["variable", "variable_label", "metric_family"], sort=False)
        .agg(
            n_robust_associations=("metric_id", "size"),
            maximum_absolute_spearman_rho=("absolute_spearman_rho", "max"),
        )
        .reset_index()
    )
    if not initial_summary.empty:
        totals = (
            initial.groupby(["variable", "variable_label"], sort=False)
            .agg(
                total_robust_associations=("metric_id", "size"),
                maximum_absolute_spearman_rho_all_families=(
                    "absolute_spearman_rho",
                    "max",
                ),
            )
            .reset_index()
        )
        initial_summary = initial_summary.merge(
            totals,
            on=["variable", "variable_label"],
            how="left",
            validate="many_to_one",
        )

    filter_summary = pd.DataFrame(
        [
            {
                "stage": "all_variable_metric_pairs",
                "n_associations": len(associations),
            },
            {
                "stage": f"absolute_spearman_rho_ge_{ROBUST_ABSOLUTE_RHO}",
                "n_associations": int(
                    associations["passes_absolute_rho_threshold"].sum()
                ),
            },
            {
                "stage": (
                    "plus_loo_same_direction_fraction_ge_"
                    f"{ROBUST_LOO_DIRECTION_FRACTION}"
                ),
                "n_associations": int(
                    (
                        associations["passes_absolute_rho_threshold"]
                        & associations["passes_loo_direction_threshold"]
                    ).sum()
                ),
            },
            {
                "stage": f"plus_within_family_q_lt_{ROBUST_WITHIN_FAMILY_Q}",
                "n_associations": int(
                    (
                        associations["passes_absolute_rho_threshold"]
                        & associations["passes_loo_direction_threshold"]
                        & associations["passes_within_family_q_threshold"]
                    ).sum()
                ),
            },
            {
                "stage": "plus_bootstrap_95pct_ci_excludes_zero",
                "n_associations": len(robust),
            },
            {
                "stage": "equation_relevant_robust_associations",
                "n_associations": len(relevant),
            },
        ]
    )
    return {
        "robust": robust,
        "relevant": relevant,
        "paired": paired,
        "direct": direct,
        "initial": initial,
        "initial_summary": initial_summary,
        "unused": unused,
        "filter_summary": filter_summary,
    }


def choose_top_variables(
    associations: pd.DataFrame, top_n: int, variable_order: dict[str, int]
) -> list[str]:
    score = associations.groupby("variable")["stable_score"].max()
    ordered = sorted(
        score.index,
        key=lambda variable: (-float(score[variable]), variable_order[variable]),
    )
    return ordered[: min(top_n, len(ordered))]


def heatmap_panel(
    ax: plt.Axes,
    subset: pd.DataFrame,
    variables: list[str],
    metrics: list[str],
    variable_labels: dict[str, str],
    metric_labels: dict[str, str],
    title: str,
    show_ylabels: bool = True,
) -> plt.AxesImage:
    indexed = subset.set_index(["variable", "metric_id"])
    matrix = np.array(
        [
            [indexed.loc[(variable, metric), "spearman_rho"] for metric in metrics]
            for variable in variables
        ],
        dtype=float,
    )
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
    )
    ax.set_title(title)
    ax.set_xticks(np.arange(len(metrics)), [metric_labels[item] for item in metrics])
    ax.tick_params(axis="x", labelrotation=65, labelsize=7)
    ax.set_yticks(np.arange(len(variables)))
    if show_ylabels:
        ax.set_yticklabels([variable_labels[item] for item in variables], fontsize=8)
    else:
        ax.tick_params(axis="y", labelleft=False)

    direct = subset[
        subset["relationship_to_metric"].str.contains(
            "direct_rate_law|direct_viability"
        )
    ]
    direct_pairs = set(zip(direct["variable"], direct["metric_id"]))
    for row_index, variable in enumerate(variables):
        for column_index, metric in enumerate(metrics):
            if (variable, metric) in direct_pairs:
                ax.scatter(
                    column_index,
                    row_index,
                    s=20,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=0.7,
                )
    return image


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        export_figure(
            fig, output_dir / f"{stem}.{suffix}", dpi=400, bbox_inches="tight"
        )
    plt.close(fig)


def compact_association_label(row: pd.Series, include_context: bool) -> str:
    if row["metric_family"] == "traffic":
        metric = f"R{int(row['reaction_id'])} traffic"
    elif row["metric_family"] == "baseline_viability":
        metric = "viability under ALK80"
    elif row["metric_family"] in {"local_viability", "strong_viability"}:
        scale = "local" if row["metric_family"] == "local_viability" else "80%"
        metric = f"R{int(row['reaction_id'])} {scale} Δviability"
    else:
        family = {
            "local_control": "local control",
            "strong_control": "80% control",
            "nonlinearity": "nonlinearity",
        }[row["metric_family"]]
        observable = str(row["observable"]).replace("total_", "")
        metric = f"R{int(row['reaction_id'])}→{observable} {family}"
    label = f"{row['variable_label']}  —  {metric}"
    if include_context:
        variant = "V3−V1" if row["variant"] == PAIRED_VARIANT else row["variant"]
        condition = (
            "untreated" if row["condition"] == "untreated" else "ALK80 background"
        )
        label += f" | {variant}, {condition}"
    return label


def provenance_marker(relationship: str) -> str:
    if relationship in DIRECT_RATE_RELATIONSHIPS:
        return "s"
    if relationship == "estimated_initial_condition_input":
        return "o"
    if relationship in UNUSED_RELATIONSHIPS:
        return "X"
    return "D"


def plot_association_forest(
    frame: pd.DataFrame,
    output_dir: Path,
    stem: str,
    title: str,
    footer: str,
    include_context: bool,
) -> None:
    if frame.empty:
        return
    ordered = frame.sort_values(
        ["metric_family", "spearman_rho"], ascending=[True, True], kind="stable"
    ).reset_index(drop=True)
    height = max(5.0, 0.42 * len(ordered) + 2.2)
    fig, ax = plt.subplots(figsize=(13, height))
    for position, row in ordered.iterrows():
        colour = FAMILY_COLORS[row["metric_family"]]
        low = float(row["bootstrap_rank_pair_ci_low"])
        high = float(row["bootstrap_rank_pair_ci_high"])
        rho = float(row["spearman_rho"])
        ax.plot([low, high], [position, position], color=colour, linewidth=2.0)
        ax.scatter(
            rho,
            position,
            s=58,
            marker=provenance_marker(str(row["relationship_to_metric"])),
            color=colour,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlim(-1.0, 1.0)
    ax.set_yticks(
        np.arange(len(ordered)),
        [
            compact_association_label(row, include_context)
            for _, row in ordered.iterrows()
        ],
        fontsize=8,
    )
    ax.set_xlabel("Spearman rank correlation (point) and 95% rank-bootstrap interval")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)

    present_families = [
        family for family in FAMILY_ORDER if family in set(ordered["metric_family"])
    ]
    family_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=FAMILY_COLORS[family],
            label=FAMILY_LABELS[family],
            markersize=6,
        )
        for family in present_families
    ]
    if family_handles:
        ax.legend(
            handles=family_handles,
            title="Metric family",
            frameon=False,
            fontsize=8,
            title_fontsize=8,
            loc="best",
        )
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save_figure(fig, output_dir, stem)


def plot_robust_paired_associations(paired: pd.DataFrame, output_dir: Path) -> None:
    plot_association_forest(
        paired,
        output_dir,
        "robust_paired_untreated_v3_v1_associations",
        "Robust fitted-variable associations with untreated V3−V1 model differences",
        "Positive rho makes the within-fit V3−V1 metric more positive; negative rho makes it more negative. "
        "Circles are fitted initial pools, squares direct rate-law parameters, and diamonds indirect/network-or-covariance associations.",
        include_context=False,
    )


def plot_robust_direct_associations(direct: pd.DataFrame, output_dir: Path) -> None:
    plot_association_forest(
        direct,
        output_dir,
        "robust_direct_rate_law_associations",
        "Robust associations in which the fitted parameter enters the reaction rate law",
        "These are the associations closest to the model equations, but correlation across accepted fits is still not a sensitivity "
        "or variance contribution. Context is shown explicitly for every metric.",
        include_context=True,
    )


def plot_initial_condition_recurrence(
    initial: pd.DataFrame, initial_summary: pd.DataFrame, output_dir: Path
) -> None:
    if initial.empty or initial_summary.empty:
        return
    totals = (
        initial.groupby(["variable", "variable_label"], sort=False)
        .agg(
            total=("metric_id", "size"),
            maximum_absolute_rho=("absolute_spearman_rho", "max"),
        )
        .reset_index()
        .sort_values(["total", "maximum_absolute_rho"], ascending=[True, True])
    )
    variables = totals["variable"].tolist()
    labels = totals["variable_label"].tolist()
    y = np.arange(len(variables))
    left = np.zeros(len(variables), dtype=float)
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.7 * len(variables) + 2.5)))
    for family in FAMILY_ORDER:
        counts = (
            initial[initial["metric_family"] == family]
            .groupby("variable")
            .size()
            .reindex(variables, fill_value=0)
            .to_numpy(float)
        )
        if np.any(counts):
            ax.barh(
                y,
                counts,
                left=left,
                color=FAMILY_COLORS[family],
                label=FAMILY_LABELS[family],
                edgecolor="white",
                linewidth=0.5,
            )
            left += counts
    for position, row in totals.reset_index(drop=True).iterrows():
        ax.text(
            float(row["total"]) + 0.3,
            position,
            f"max |ρ|={float(row['maximum_absolute_rho']):.2f}",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(y, labels)
    ax.set_xlabel("Number of robust variable–metric associations")
    ax.set_title(
        "Recurrence of fitted initial protein/substrate pools in robust associations"
    )
    ax.set_xlim(0, max(left) * 1.28 if len(left) else 1)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    fig.text(
        0.5,
        0.01,
        "Counts summarize recurrence across related metrics; they are not sensitivity magnitudes or independent evidence. "
        "Only initial-condition inputs passing the full compact-summary filter are shown.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    save_figure(fig, output_dir, "robust_initial_condition_recurrence")


def plot_covariance_warnings(unused: pd.DataFrame, output_dir: Path) -> None:
    if unused.empty:
        return
    # One strongest example per unused fitted variable is enough to demonstrate
    # the warning without allowing repeated correlated metrics to dominate.
    selected_indices = unused.groupby("variable", sort=False)[
        "absolute_spearman_rho"
    ].idxmax()
    selected = unused.loc[selected_indices].copy()
    plot_association_forest(
        selected,
        output_dir,
        "robust_unused_variable_covariance_warnings",
        "Strong associations that cannot be direct effects in these simulations",
        "Each displayed variable was unused by the corresponding model-metric calculation. "
        "The association therefore demonstrates calibration covariance or compensation and motivates Step 5B.",
        include_context=True,
    )


def plot_family_overview(
    associations: pd.DataFrame,
    variable_catalogue: pd.DataFrame,
    output_dir: Path,
) -> None:
    variable_order = variable_catalogue.set_index("variable")[
        "variable_order"
    ].to_dict()
    variable_labels = variable_catalogue.set_index("variable")[
        "variable_label"
    ].to_dict()
    indices = associations.groupby(["variable", "metric_family"])[
        "stable_score"
    ].idxmax()
    strongest = associations.loc[indices]
    variables = choose_top_variables(strongest, 25, variable_order)
    indexed = strongest.set_index(["variable", "metric_family"])
    matrix = np.array(
        [
            [indexed.loc[(variable, family), "spearman_rho"] for family in FAMILY_ORDER]
            for variable in variables
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 11))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(
        np.arange(len(FAMILY_ORDER)),
        [FAMILY_LABELS[family] for family in FAMILY_ORDER],
        rotation=40,
        ha="right",
    )
    ax.set_yticks(
        np.arange(len(variables)),
        [variable_labels[item] for item in variables],
        fontsize=8,
    )
    ax.set_title(
        "Strongest stable fitted-variable association within each metric family"
    )
    fig.colorbar(image, ax=ax, label="Spearman rank correlation")
    fig.text(
        0.5,
        0.01,
        "Each cell shows the signed association for the metric maximizing |rho| × leave-one-fit-out direction stability. "
        "Selection is descriptive, not a variance decomposition.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output_dir, "parameter_association_family_overview")


def paired_untreated_subset(
    associations: pd.DataFrame, families: set[str]
) -> pd.DataFrame:
    return associations[
        associations["metric_family"].isin(families)
        & (associations["variant"] == PAIRED_VARIANT)
        & (associations["condition"] == "untreated")
    ].copy()


def ordered_reaction_metrics(subset: pd.DataFrame, family: str) -> list[str]:
    order = {reaction: index for index, reaction in enumerate(SELECTED_REACTIONS)}
    output_order = {
        name: index
        for index, name in enumerate(
            ("total_pALK", "pAKT", "pERK", "PIP3", "reaction_activity", "viability")
        )
    }
    catalogue = subset[subset["metric_family"] == family][
        ["metric_id", "reaction_id", "observable"]
    ].drop_duplicates()
    catalogue["_reaction"] = catalogue["reaction_id"].map(order)
    catalogue["_output"] = catalogue["observable"].map(output_order)
    return catalogue.sort_values(["_reaction", "_output"])["metric_id"].tolist()


def plot_paired_traffic(
    associations: pd.DataFrame,
    variable_catalogue: pd.DataFrame,
    output_dir: Path,
) -> None:
    subset = paired_untreated_subset(associations, {"traffic"})
    variable_order = variable_catalogue.set_index("variable")[
        "variable_order"
    ].to_dict()
    variable_labels = variable_catalogue.set_index("variable")[
        "variable_label"
    ].to_dict()
    variables = choose_top_variables(subset, 20, variable_order)
    metrics = ordered_reaction_metrics(subset, "traffic")
    labels = {
        row.metric_id: f"R{int(row.reaction_id)}"
        for row in subset.drop_duplicates("metric_id").itertuples(index=False)
    }
    fig, ax = plt.subplots(figsize=(8, 9))
    image = heatmap_panel(
        ax,
        subset,
        variables,
        metrics,
        variable_labels,
        labels,
        "Fitted variables associated with untreated V3−V1 reaction-traffic differences",
    )
    fig.colorbar(image, ax=ax, label="Spearman rank correlation")
    fig.text(
        0.5,
        0.01,
        "Positive: larger parameter values accompany a more positive V3−V1 traffic difference. "
        "Open circles mark direct rate-law parameters.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output_dir, "paired_untreated_traffic_parameter_associations")


def plot_paired_control(
    associations: pd.DataFrame,
    variable_catalogue: pd.DataFrame,
    output_dir: Path,
) -> None:
    families = {"local_control", "strong_control", "nonlinearity"}
    subset = paired_untreated_subset(associations, families)
    variable_order = variable_catalogue.set_index("variable")[
        "variable_order"
    ].to_dict()
    variable_labels = variable_catalogue.set_index("variable")[
        "variable_label"
    ].to_dict()
    variables = choose_top_variables(subset, 22, variable_order)
    fig, axes = plt.subplots(3, 1, figsize=(15, 16), sharey=True)
    last_image: plt.AxesImage | None = None
    for index, (family, ax) in enumerate(
        zip(("local_control", "strong_control", "nonlinearity"), axes)
    ):
        metrics = ordered_reaction_metrics(subset, family)
        family_subset = subset[subset["metric_family"] == family]
        labels = {
            row.metric_id: f"R{int(row.reaction_id)}→{row.observable.replace('total_', '')}"
            for row in family_subset.drop_duplicates("metric_id").itertuples(
                index=False
            )
        }
        last_image = heatmap_panel(
            ax,
            family_subset,
            variables,
            metrics,
            variable_labels,
            labels,
            FAMILY_LABELS[family],
            show_ylabels=True,
        )
    if last_image is not None:
        colour_axis = fig.add_axes([0.925, 0.20, 0.012, 0.60])
        fig.colorbar(last_image, cax=colour_axis, label="Spearman rank correlation")
    fig.suptitle(
        "Fitted variables associated with untreated paired V3−V1 signalling-control metrics",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.01,
        "For control, positive rho means a more positive V3−V1 coefficient difference. "
        "For nonlinearity, it means a more positive V3−V1 buffering residual. Open circles mark direct rate-law parameters.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(top=0.94, bottom=0.07, hspace=0.48, right=0.90)
    save_figure(fig, output_dir, "paired_untreated_control_parameter_associations")


def plot_paired_viability(
    associations: pd.DataFrame,
    variable_catalogue: pd.DataFrame,
    output_dir: Path,
) -> None:
    paired = associations[associations["variant"] == PAIRED_VARIANT].copy()
    local = paired[
        (paired["metric_family"] == "local_viability")
        & (paired["condition"] == "untreated")
    ]
    strong = paired[
        (paired["metric_family"] == "strong_viability")
        & (paired["condition"] == "untreated")
    ]
    baseline = paired[paired["metric_family"] == "baseline_viability"]
    subset = pd.concat([baseline, local, strong], ignore_index=True)
    variable_order = variable_catalogue.set_index("variable")[
        "variable_order"
    ].to_dict()
    variable_labels = variable_catalogue.set_index("variable")[
        "variable_label"
    ].to_dict()
    variables = choose_top_variables(subset, 22, variable_order)
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 10), sharey=True, gridspec_kw={"width_ratios": [1, 5, 5]}
    )
    panels = [
        (baseline, "baseline_viability", "ALK80 viability", ["ALK80"]),
        (local, "local_viability", "Local reaction Δviability", None),
        (strong, "strong_viability", "Strong reaction Δviability", None),
    ]
    last_image: plt.AxesImage | None = None
    for index, (frame, family, title, fixed_labels) in enumerate(panels):
        metrics = ordered_reaction_metrics(frame, family)
        if fixed_labels is None:
            labels = {
                row.metric_id: f"R{int(row.reaction_id)}"
                for row in frame.drop_duplicates("metric_id").itertuples(index=False)
            }
        else:
            labels = dict(zip(metrics, fixed_labels))
        last_image = heatmap_panel(
            axes[index],
            frame,
            variables,
            metrics,
            variable_labels,
            labels,
            title,
            show_ylabels=index == 0,
        )
    if last_image is not None:
        colour_axis = fig.add_axes([0.925, 0.20, 0.012, 0.60])
        fig.colorbar(last_image, cax=colour_axis, label="Spearman rank correlation")
    fig.suptitle(
        "Fitted variables associated with paired V3−V1 viability-score variability",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.01,
        "Positive rho means larger parameter values accompany a more positive V3−V1 score difference. "
        "Open circles mark direct rate-law or viability-readout relationships; score magnitudes are not survival probabilities.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(top=0.93, bottom=0.08, wspace=0.18, right=0.90)
    save_figure(fig, output_dir, "paired_viability_parameter_associations")


def plot_magnitude_stability(associations: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    for family in FAMILY_ORDER:
        subset = associations[associations["metric_family"] == family]
        ax.scatter(
            subset["absolute_spearman_rho"],
            subset["loo_same_direction_fraction"],
            s=8,
            alpha=0.22,
            color=FAMILY_COLORS[family],
            label=FAMILY_LABELS[family],
            rasterized=True,
        )
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(0.9, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.45, 1.01)
    ax.set_xlabel("Absolute Spearman rank correlation")
    ax.set_ylabel("Leave-one-fit-out same-direction fraction")
    ax.set_title("Association magnitude versus leave-one-fit-out stability")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.text(
        0.5,
        0.01,
        "Dashed guides mark |rho| = 0.5 and 90% leave-one-fit-out direction agreement. "
        "They are descriptive guides, not significance or causality thresholds.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output_dir, "association_magnitude_vs_leave_one_out_stability")


def main() -> int:
    args = parse_args()
    if args.max_fits is not None and args.max_fits < MINIMUM_CORRELATION_FITS:
        raise ValueError(
            f"--max-fits must be at least {MINIMUM_CORRELATION_FITS} for correlations."
        )
    if args.bootstrap_resamples < 0:
        raise ValueError("--bootstrap-resamples cannot be negative.")
    if args.bootstrap_top_per_metric < 0:
        raise ValueError("--bootstrap-top-per-metric cannot be negative.")

    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (
        PARAMETER_ASSOCIATION_OUTPUT
        if not limited_run
        else PARAMETER_ASSOCIATION_OUTPUT.parent
        / f"parameter_association_smoke_{args.max_fits}_fits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fits = load_accepted_fits(args.max_fits)
    if not limited_run and len(fits) != EXPECTED_FITS:
        raise RuntimeError("A full Step 5A scientific run requires all 42 fits.")

    calibration, parameter_catalogue, species_catalogue = load_source_catalogs()
    fitted_variables = load_fitted_variable_matrix(
        fits, calibration, parameter_catalogue, species_catalogue
    )
    fit_ids = fitted_variables["fit_id"].tolist()
    metrics, metric_catalogue = load_analysis_metrics(fit_ids)

    print(
        f"Step 5A association run: {len(fits)} fits, {len(calibration)} variables, "
        f"{len(metric_catalogue)} metrics.",
        flush=True,
    )
    associations = calculate_associations(
        fitted_variables,
        calibration,
        metrics,
        metric_catalogue,
        args.bootstrap_resamples,
        args.bootstrap_top_per_metric,
    )
    associations = add_robustness_flags(associations)
    compact_summaries = build_compact_summary_tables(associations)
    family_summary = build_family_summary(associations)
    top = associations[
        associations["rank_absolute_within_metric"] <= args.bootstrap_top_per_metric
    ].copy()

    fitted_variables.to_csv(
        output_dir / "fitted_variables_by_fit.csv.gz", index=False, compression="gzip"
    )
    calibration.to_csv(output_dir / "fitted_variable_catalog.csv", index=False)
    metrics.to_csv(
        output_dir / "analysis_metrics_by_fit.csv.gz", index=False, compression="gzip"
    )
    metric_catalogue.to_csv(output_dir / "analysis_metric_catalog.csv", index=False)
    associations.to_csv(
        output_dir / "parameter_metric_associations.csv.gz",
        index=False,
        compression="gzip",
    )
    top.to_csv(output_dir / "top_parameter_associations.csv", index=False)
    family_summary.to_csv(output_dir / "parameter_family_summary.csv", index=False)
    compact_summaries["robust"].to_csv(
        output_dir / "robust_parameter_associations.csv", index=False
    )
    compact_summaries["relevant"].to_csv(
        output_dir / "robust_equation_relevant_associations.csv", index=False
    )
    compact_summaries["paired"].to_csv(
        output_dir / "robust_paired_untreated_associations.csv", index=False
    )
    compact_summaries["direct"].to_csv(
        output_dir / "robust_direct_rate_law_associations.csv", index=False
    )
    compact_summaries["initial_summary"].to_csv(
        output_dir / "robust_initial_condition_summary.csv", index=False
    )
    compact_summaries["unused"].to_csv(
        output_dir / "robust_unused_variable_covariance_warnings.csv", index=False
    )
    compact_summaries["filter_summary"].to_csv(
        output_dir / "robust_association_filter_summary.csv", index=False
    )

    plot_family_overview(associations, calibration, output_dir)
    plot_paired_traffic(associations, calibration, output_dir)
    plot_paired_control(associations, calibration, output_dir)
    plot_paired_viability(associations, calibration, output_dir)
    plot_magnitude_stability(associations, output_dir)
    plot_robust_paired_associations(compact_summaries["paired"], output_dir)
    plot_robust_direct_associations(compact_summaries["direct"], output_dir)
    plot_initial_condition_recurrence(
        compact_summaries["initial"],
        compact_summaries["initial_summary"],
        output_dir,
    )
    plot_covariance_warnings(compact_summaries["unused"], output_dir)

    print(f"Step 5A outputs written to: {output_dir}")
    if limited_run:
        print("Development-only limited run; rerun without --max-fits for science.")
    else:
        print("Full 42-fit fitted-variable association analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

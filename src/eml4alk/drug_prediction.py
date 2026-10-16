"""Target-pair enumeration, within-fit ranking, and across-fit rank summaries."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .perturbations import PredictionScenario, TARGET_EFFECTS


def target_pairs(scenario: PredictionScenario) -> tuple[tuple[str, str], ...]:
    """Return unique unordered target pairs for a scenario.

    A fixed-ALK background excludes pALK from the two additional targets so
    that each pair represents two additional perturbations.
    """

    targets = tuple(TARGET_EFFECTS)
    if scenario.alk_inhibition > 0:
        targets = tuple(target for target in targets if target != "pALK")
    return tuple(combinations(targets, 2))


def rank_within_fits(predictions: pd.DataFrame, method: str = "average") -> pd.DataFrame:
    """Rank target pairs by ascending viability within each fit and condition."""

    grouping = ["model", "fit_id", "seed", "variant", "scenario"]
    required = set(grouping + ["target_a", "target_b", "predicted_viability"])
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
    ranked_parts: list[pd.DataFrame] = []
    for _, group in predictions.groupby(grouping, sort=False, dropna=False):
        values = group["predicted_viability"].to_numpy(float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Cannot rank non-finite predicted viabilities.")
        ranked = group.copy()
        ranked["rank"] = rankdata(values, method=method)
        ranked_parts.append(ranked)
    if not ranked_parts:
        return predictions.assign(rank=pd.Series(dtype=float))
    return pd.concat(ranked_parts, ignore_index=True)


def summarize_ranks(ranked: pd.DataFrame) -> pd.DataFrame:
    """Summarize viability and rank uncertainty across accepted fits."""

    grouping = ["model", "variant", "scenario", "target_a", "target_b"]
    required = set(grouping + ["rank", "predicted_viability", "fit_id"])
    missing = required - set(ranked.columns)
    if missing:
        raise ValueError(f"Ranked prediction table is missing columns: {sorted(missing)}")
    return (
        ranked.groupby(grouping, as_index=False, sort=False)
        .agg(
            n_fits=("fit_id", "nunique"),
            mean_viability=("predicted_viability", "mean"),
            median_viability=("predicted_viability", "median"),
            mean_rank=("rank", "mean"),
            median_rank=("rank", "median"),
            rank_standard_deviation=("rank", "std"),
        )
        .sort_values(["model", "variant", "scenario", "mean_rank", "target_a", "target_b"])
        .reset_index(drop=True)
    )


def write_prediction_tables(ranked: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Write raw within-fit predictions and their across-fit summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "drug_pair_predictions.csv"
    summary_path = output_dir / "drug_pair_rank_summary.csv"
    ranked.to_csv(raw_path, index=False)
    summarize_ranks(ranked).to_csv(summary_path, index=False)
    return raw_path, summary_path


def iter_prediction_jobs(
    fits: Iterable[Any],
    variants: Sequence[str],
    scenarios: Sequence[PredictionScenario],
) -> Iterable[tuple[Any, str, PredictionScenario, str, str]]:
    """Yield jobs in a stable order for a simulation backend."""

    for fit in fits:
        for variant in variants:
            for scenario in scenarios:
                for target_a, target_b in target_pairs(scenario):
                    yield fit, variant, scenario, target_a, target_b


def select_top_pairs(rank_summary: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Select the same across-fit mean-rank leaders as the existing top-pair plot."""
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    keys = ["model", "variant", "scenario", "target_a", "target_b"]
    if rank_summary.duplicated(keys).any():
        raise ValueError("Duplicate pairs in the rank summary.")
    if not np.all(np.isfinite(rank_summary["mean_rank"].to_numpy(float))):
        raise ValueError("Non-finite mean ranks.")
    ordered = rank_summary.sort_values(
        ["model", "variant", "scenario", "mean_rank", "target_a", "target_b"], kind="stable")
    selected = ordered.groupby(["model", "variant", "scenario"], sort=False).head(top_n).copy()
    selected["selection_order"] = selected.groupby(["model", "variant", "scenario"]).cumcount() + 1
    return selected.reset_index(drop=True)

"""Per-fit time-mean concentrations and reaction rates for ranked target pairs."""
from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .drug_prediction import select_top_pairs
from .perturbations import PredictionScenario, parameter_activity_map


REACTION_LABELS = {
    3: "PI3K + pErbB1 → pErbB1_PI3K",
    6: "Shc + pErbB1 → pErbB1_Shc",
    12: "PI3K + pErbB2_3 → pErbB2_3_PI3K",
    15: "Shc + pErbB2_3 → pErbB2_3_Shc",
    20: "PI3K + pALK → pALK_PI3K",
    23: "Shc + pALK → pALK_Shc",
    32: "Ras_GDP → Ras_GTP (pShc_GS)",
    35: "Raf → aRaf",
    37: "MEK → pMEK",
    39: "ERK → pERK",
    42: "PI → PIP3",
    44: "AKT → pAKT",
}
REACTION_IDS = tuple(REACTION_LABELS)


def mean_reaction_fluxes(engine: Any, solution: Any) -> np.ndarray:
    """Average instantaneous rates across the supplied time grid.

    Inhibition and variant switches must come from the actual solver parameters,
    not the original fit vector. Terminal readout multipliers are deliberately
    absent: they affect viability only in the existing prediction model.
    """
    rates = engine.model.equation.flux(
        solution.t, solution.y, solution.context_parameters, maximum=np.maximum,
    )
    values = np.column_stack([rates[index] for index in REACTION_IDS])
    if values.shape != (len(solution.t), len(REACTION_IDS)) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid reaction flux trajectory.")
    return values.mean(axis=0)


def simulate_ranked_fluxes(
    *, engine: Any, fits: Sequence[Any], variants: Sequence[str],
    scenarios: Sequence[PredictionScenario], rank_summary: pd.DataFrame,
    pair_activity_fraction: float, top_n: int,
    time_points: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate shared leaders and control, plus ALK alone outside ALK backgrounds.

    The union of each variant's top pairs is evaluated in all variants so the
    comparison panel uses identical conditions. Percent changes use the same fit
    and HRG/fixed-ALK background as denominator. A zero control leaves the percentage
    undefined (NaN), while the absolute flux is retained.
    """
    if not fits or not 0 < pair_activity_fraction < 1:
        raise ValueError("Flux analysis requires fits and an activity fraction in (0, 1).")
    if rank_summary.empty or set(rank_summary["model"]) != {engine.model.name}:
        raise ValueError("Rank summary does not match the flux-analysis model.")
    if len({fit.fit_id for fit in fits}) != len(fits):
        raise ValueError("Duplicate parameter sets in flux analysis.")
    selected = select_top_pairs(rank_summary, top_n)
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        leaders = selected.loc[(selected["scenario"] == scenario.name)
                               & selected["variant"].isin(variants)]
        if set(leaders["variant"]) != set(variants):
            raise ValueError(f"Missing ranked variants for {scenario.name}.")
        # Sort by the best rank of either variant; ties use stable target names.
        union = (leaders.groupby(["target_a", "target_b"], as_index=False)["mean_rank"].min()
                 .sort_values(["mean_rank", "target_a", "target_b"]))
        background_activities = {"pALK": scenario.alk_activity} if scenario.alk_inhibition > 0 else {}
        conditions = [{"condition": "Uninhibited", "kind": "control", "activities": {},
                       "target_a": "", "target_b": "", "matched_control": not bool(background_activities)}]
        # In ALK backgrounds, ALK alone is only the reference for percent changes.
        # Otherwise use the same inhibition strength as the target pairs.
        if scenario.alk_inhibition == 0:
            conditions.append({"condition": f"pALK only ({100 * (1 - pair_activity_fraction):g}%)",
                               "kind": "alk_only", "activities": {"pALK": pair_activity_fraction},
                               "target_a": "", "target_b": "", "matched_control": False})
        for target_a, target_b in union[["target_a", "target_b"]].itertuples(index=False, name=None):
            activities = {**background_activities,
                          target_a: pair_activity_fraction,
                          target_b: pair_activity_fraction}
            conditions.append({"condition": f"{target_a} + {target_b}", "kind": "pair",
                               "activities": activities, "target_a": target_a, "target_b": target_b,
                               "matched_control": False})
        for variant in variants:
            for fit in fits:
                engine.validate_fit(fit)
                cache: dict[tuple[tuple[int, float], ...], np.ndarray] = {}

                def calculate(activities: dict[str, float]) -> np.ndarray:
                    parameter_activities, _ = parameter_activity_map(engine.model, activities)
                    # Readout-only inhibition is not part of the ODE. Cache on
                    # parameter effects so such a condition gives identical fluxes.
                    key = tuple(sorted(parameter_activities.items()))
                    if key not in cache:
                        solution = engine.solve_context(
                            fit.parameters, fit.initial_values, variant=variant,
                            with_hrg=scenario.with_hrg, parameter_activities=parameter_activities,
                            time_points=time_points)
                        cache[key] = mean_reaction_fluxes(engine, solution)
                    return cache[key]

                control_means = calculate(background_activities)
                for order, condition in enumerate(conditions):
                    means = calculate(condition["activities"])
                    _, readouts = parameter_activity_map(engine.model, condition["activities"])
                    matched_change = np.full(len(means), np.nan)
                    np.divide(100.0 * (means - control_means), control_means,
                              out=matched_change, where=control_means != 0)
                    if np.any(np.isinf(matched_change)):
                        raise ValueError("Non-finite relative reaction change.")
                    for reaction, mean, control_mean, change in zip(REACTION_IDS, means, control_means, matched_change):
                        rows.append({
                            "model": fit.model, "fit_id": fit.fit_id, "seed": fit.seed,
                            "variant": variant, "scenario": scenario.name,
                            "with_hrg": scenario.with_hrg, "base_alk_inhibition": scenario.alk_inhibition,
                            "condition": condition["condition"], "condition_order": order,
                            "condition_kind": condition["kind"],
                            "is_matched_control": condition["matched_control"],
                            "target_a": condition["target_a"], "target_b": condition["target_b"],
                            "target_activities": json.dumps(condition["activities"], sort_keys=True),
                            "has_readout_effects": bool(readouts),
                            "reaction": reaction,
                            "mean_flux": float(mean), "matched_control_mean_flux": float(control_mean),
                            "matched_change_percent": float(change),
                        })
    return pd.DataFrame(rows), selected

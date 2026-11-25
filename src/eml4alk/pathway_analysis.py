"""Numerical inputs for pathway comparisons using each model's accepted fits."""

from __future__ import annotations

from itertools import combinations, product
from typing import Sequence

import numpy as np
import pandas as pd

from .perturbations import PATHWAY_TARGETS
from .results import FitResult
from .simulation import SimulationEngine, simulate_target_signals


ERK_TARGETS = PATHWAY_TARGETS["MAPK/ERK"]
AKT_TARGETS = PATHWAY_TARGETS["PI3K/AKT"]
PAIR_GROUPS = (
    [(a, b, "EE") for a, b in combinations(ERK_TARGETS, 2)]
    + [(a, b, "EA") for a, b in product(AKT_TARGETS, ERK_TARGETS)]
)
STRENGTHS = tuple(percent / 100 for percent in range(5, 100, 5))
GAIN_STRENGTHS = (.1, .5, .8)
# Identifiers used in variant_signal_ratios.csv for the combined substitution.
ALL_SETTINGS = {
    "hill": (15, "k20+k23+K_COND+ErbB2_3_increment"),
    "mass_action": (11, "k20+k23+ErbB2_3_increment"),
}


def _weighted_loss(fit, signal, control):
    """Fraction of the untreated, viability-weighted pAKT and pERK signal lost."""
    total = fit.akt_coefficient * control.akt + fit.erk_coefficient * control.erk
    return (fit.akt_coefficient * (control.akt - signal.akt)
            + fit.erk_coefficient * (control.erk - signal.erk)) / total


def _target_effects(fit, variant, strength, singles, pairs):
    # Stable sorting retains the last target in the stated order in a tie.
    first = sorted(ERK_TARGETS, key=singles.get)[-1]
    best_akt = sorted(AKT_TARGETS, key=singles.get)[-1]
    partners = [(b if a == first else a, loss) for a, b, loss in pairs
                if first in (a, b)]
    erk, erk_loss = sorted(
        [item for item in partners if item[0] in ERK_TARGETS], key=lambda item: item[1],
    )[-1]
    akt, akt_loss = sorted(
        [item for item in partners if item[0] in AKT_TARGETS], key=lambda item: item[1],
    )[-1]
    row = dict(
        fit_id=fit.fit_id, variant=variant, inhibition_strength=strength,
        best_single_erk_target=first, best_single_akt_target=best_akt,
        single_erk_loss=singles[first], single_akt_loss=singles[best_akt],
        second_erk_target=erk, second_akt_target=akt,
        same_branch_pair_loss=erk_loss, cross_branch_pair_loss=akt_loss,
        additional_erk_loss=erk_loss - singles[first],
        additional_akt_loss=akt_loss - singles[first],
        second_erk_single_loss=singles[erk], second_akt_single_loss=singles[akt],
    )
    for branch in ("erk", "akt"):
        row[f"{branch}_pair_minus_single_sum"] = (
            row[f"additional_{branch}_loss"] - row[f"second_{branch}_single_loss"]
        )
    return row


def _variant_signal_ratios(engine, fit, controls):
    # Replacing all variant settings gives the same equations and initial
    # concentrations as untreated V1, including the V1 level of ErbB2_3.
    settings = [(0, "none", controls["V3"])]
    for mask, name in ((1, "k20"), (2, "k23")):
        parameters = fit.parameters.copy()
        parameters[engine.model.parameter_index(name + "_V3")] = parameters[
            engine.model.parameter_index(name + "_V1")
        ]
        solution = engine.solve_context(parameters, fit.initial_values, variant="V3", with_hrg=False)
        settings.append((mask, name, engine.summarize_signals(solution)))
    mask, name = ALL_SETTINGS[fit.model]
    settings.append((mask, name, controls["V1"]))

    rows = []
    for mask, name, control in settings:
        akt = fit.akt_coefficient * control.akt
        erk = fit.erk_coefficient * control.erk
        if not akt > 0 or not erk > 0:
            raise ValueError(f"Nonpositive weighted signal in {fit.fit_id}, mask {mask}.")
        rows.append(dict(
            fit_id=fit.fit_id, mask=mask, switches=name,
            control_akt=control.akt, control_erk=control.erk,
            weighted_akt=akt, weighted_erk=erk, weighted_signal_total=akt + erk,
            effective_weight_ratio=akt / erk,
        ))
    return rows


def _calculate_fit(engine, fit):
    """Compare ERK–ERK (EE) and ERK–AKT (EA) pairs without HRG or ALK inhibition."""
    engine.validate_fit(fit)
    curve_rows, gain_rows = [], []
    controls = {}
    for variant in ("V1", "V3"):
        control = simulate_target_signals(engine, fit, variant, {}, with_hrg=False)
        controls[variant] = control
        intercept = fit.viability_intercept
        denominator = (intercept + fit.akt_coefficient * control.akt
                       + fit.erk_coefficient * control.erk)
        if denominator == 0 or denominator - intercept <= 0:
            raise ValueError(f"Undefined pathway normalization in {fit.fit_id}, {variant}.")
        for strength in STRENGTHS:
            # Match the 0.2 activity used in the 80% pair predictions exactly.
            activity = 0.2 if strength == 0.8 else 1.0 - strength
            minima = {"EE": np.inf, "EA": np.inf}
            pair_losses = []
            for first, second, group in PAIR_GROUPS:
                signal = simulate_target_signals(
                    engine, fit, variant, {first: activity, second: activity}, with_hrg=False,
                )
                viability = engine.viability_from_summaries(
                    signal, control, intercept=intercept,
                    akt_coefficient=fit.akt_coefficient, erk_coefficient=fit.erk_coefficient,
                )
                minima[group] = min(minima[group], viability)
                if strength in GAIN_STRENGTHS:
                    pair_losses.append((first, second, _weighted_loss(fit, signal, control)))
            score = minima["EA"] - minima["EE"]
            curve_rows.append(dict(
                fit_id=fit.fit_id, variant=variant, inhibition_strength=strength,
                score_min=score, denominator=denominator, intercept=intercept,
                normalized_score_pp=score * denominator / (denominator - intercept),
            ))
            if strength in GAIN_STRENGTHS:
                singles = {}
                for target in (*ERK_TARGETS, *AKT_TARGETS):
                    signal = simulate_target_signals(engine, fit, variant, {target: activity}, with_hrg=False)
                    singles[target] = _weighted_loss(fit, signal, control)
                gain_rows.append(_target_effects(fit, variant, strength, singles, pair_losses))
    return curve_rows, gain_rows, _variant_signal_ratios(engine, fit, controls)


def calculate_pathway_tables(
    engine: SimulationEngine, fits: Sequence[FitResult],
) -> dict[str, pd.DataFrame]:
    """Calculate ERK/AKT pair preference, target effects and variant substitutions."""
    curves, gains, variants = [], [], []
    for fit in fits:
        curve, gain, ratios = _calculate_fit(engine, fit)
        curves.extend(curve)
        gains.extend(gain)
        variants.extend(ratios)
    gain_table = pd.DataFrame(gains)
    summary = []
    for (variant, strength), group in gain_table.groupby(["variant", "inhibition_strength"]):
        for stage in ("single", "additional"):
            for branch in ("erk", "akt"):
                lower, median, upper = group[f"{stage}_{branch}_loss"].quantile([.25, .5, .75]) * 100
                summary.append(dict(
                    variant=variant, stage=stage, branch=branch,
                    strength_percent=int(strength * 100), n=len(group),
                    q25=lower, median=median, q75=upper,
                ))
    tables = {
        "pair_preference": pd.DataFrame(curves),
        "target_effects": gain_table,
        "target_effects_summary": pd.DataFrame(summary),
        "variant_signal_ratios": pd.DataFrame(variants),
    }
    for name, frame in tables.items():
        if not np.isfinite(frame.select_dtypes(include="number").to_numpy()).all():
            raise ValueError(f"Nonfinite values in {name}.")
    return tables

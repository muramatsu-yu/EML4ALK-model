"""Numerical inputs for pathway comparisons using each model's accepted fits."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations, product
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .perturbations import parameter_activity_map
from .results import FitResult
from .simulation import ModelAdapter, SignalSummary, SimulationEngine


ERK_TARGETS = ("pShc_GS", "Ras_GTP", "aRaf", "pMEK", "pERK")
AKT_TARGETS = ("aPI3K", "PIP3", "pAKT")
PAIR_GROUPS = (
    [(a, b, "EE") for a, b in combinations(ERK_TARGETS, 2)]
    + [(a, b, "EA") for a, b in product(AKT_TARGETS, ERK_TARGETS)]
)
STRENGTHS = tuple(float(value) for value in np.round(np.arange(.05, 1., .05), 2))
GAIN_STRENGTHS = (.1, .5, .8)
SUBSTITUTIONS = ("k20", "k23", "K_COND", "ErbB2_3_increment")
# Bits retain their meaning across models. Mass action has no K_COND term.
ALL_SETTINGS_MASK = {"hill": 0b1111, "mass_action": 0b1011}
REFERENCE_FIT_COUNTS = {"hill": 42, "mass_action": 43}
TABLE_FILENAMES = (
    "pair_preference.csv", "target_effects.csv", "target_effects_summary.csv",
    "variant_signal_ratios.csv",
)


def _signals(engine, fit, variant, targets=(), strength=0., cache=None):
    # Preserve the literal configured activities: 1 - .8 differs from .2 by
    # one floating-point bit, which can change the adaptive BDF integration.
    activity = {.1: .9, .5: .5, .8: .2}.get(strength, 1. - strength)
    parameters, readouts = parameter_activity_map(
        engine.model, {target: activity for target in targets},
    )
    key = tuple(sorted(parameters.items()))
    cache = {} if cache is None else cache
    if key not in cache:
        solution = engine.solve_context(
            fit.parameters, fit.initial_values, variant=variant,
            with_hrg=False, parameter_activities=parameters,
        )
        cache[key] = engine.summarize_signals(solution)
    raw = cache[key]
    return SignalSummary(
        raw.akt * readouts.get(engine.model.species_index("pAKT"), 1.),
        raw.erk * readouts.get(engine.model.species_index("pERK"), 1.),
    )


def _weighted_loss(fit, signal, control):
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


@dataclass
class _SubstitutionAdapter(ModelAdapter):
    omit_v3_erbb_increment: bool = False

    def apply_variant(self, parameters, initials, variant, *, with_hrg):
        parameters, state = super().apply_variant(
            parameters, initials, variant, with_hrg=with_hrg,
        )
        if self.omit_v3_erbb_increment and variant == "V3":
            index = self.species_index("ErbB2_3")
            state[index] = np.asarray(initials, float)[index]
        return parameters, state


def _variant_signal_ratios(fit, config):
    model = ModelAdapter.load(fit.model)
    rows = []
    for mask in (0, 1, 2, ALL_SETTINGS_MASK[fit.model]):
        parameters = fit.parameters.copy()
        for index, factor in enumerate(SUBSTITUTIONS[:3]):
            if mask & (1 << index):
                parameters[fit.parameter_names.index(factor + "_V3")] = parameters[
                    fit.parameter_names.index(factor + "_V1")
                ]
        substituted = replace(fit, parameters=parameters)
        adapter = _SubstitutionAdapter(model.name, model.module, model.equation, bool(mask & 8))
        engine = SimulationEngine.from_config(adapter, config, profile="viability")
        control = _signals(engine, substituted, "V3")
        akt = fit.akt_coefficient * control.akt
        erk = fit.erk_coefficient * control.erk
        if not akt > 0 or not erk > 0:
            raise ValueError(f"Nonpositive weighted signal in {fit.fit_id}, mask {mask}.")
        rows.append(dict(
            fit_id=fit.fit_id, mask=mask,
            switches="+".join(factor for index, factor in enumerate(SUBSTITUTIONS)
                              if mask & (1 << index)) or "none",
            control_akt=control.akt, control_erk=control.erk,
            weighted_akt=akt, weighted_erk=erk, weighted_signal_total=akt + erk,
            effective_weight_ratio=akt / erk,
        ))
    return rows


def _calculate_fit(job):
    fit, config = job
    engine = SimulationEngine.from_config(ModelAdapter.load(fit.model), config, profile="viability")
    engine.validate_fit(fit)
    curve_rows, gain_rows = [], []
    for variant in ("V1", "V3"):
        cache = {}
        control = _signals(engine, fit, variant, cache=cache)
        intercept = fit.viability_intercept
        denominator = (intercept + fit.akt_coefficient * control.akt
                       + fit.erk_coefficient * control.erk)
        if denominator <= 0 or denominator - intercept <= 0:
            raise ValueError(f"Nonpositive normalization in {fit.fit_id}, {variant}.")
        for strength in STRENGTHS:
            minima = {"EE": np.inf, "EA": np.inf}
            pair_losses = []
            for first, second, group in PAIR_GROUPS:
                signal = _signals(engine, fit, variant, (first, second), strength, cache)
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
                singles = {
                    target: _weighted_loss(fit, _signals(
                        engine, fit, variant, (target,), strength, cache,
                    ), control)
                    for target in (*ERK_TARGETS, *AKT_TARGETS)
                }
                gain_rows.append(_target_effects(fit, variant, strength, singles, pair_losses))
    return curve_rows, gain_rows, _variant_signal_ratios(fit, config)


def calculate_pathway_tables(
    fits: Sequence[FitResult], config: dict[str, Any], tables_dir: Path,
) -> None:
    """Calculate pathway comparisons for one model's supplied set of accepted fits."""
    fits = sorted(fits, key=lambda fit: fit.fit_id)
    models = {fit.model for fit in fits}
    if len(models) != 1 or not models.issubset(REFERENCE_FIT_COUNTS):
        raise ValueError("Pathway comparisons require fits from one model, hill or mass_action.")
    model_name = models.pop()
    count = REFERENCE_FIT_COUNTS[model_name]
    if len(fits) != count or len({fit.fit_id for fit in fits}) != count or not all(fit.accepted for fit in fits):
        raise ValueError(f"Pathway comparisons require {count} distinct accepted {model_name} fits.")
    simulation = config["simulation"]
    if ((simulation["start_seconds"], simulation["end_seconds"], simulation["step_seconds"])
            != (0., 1800., 1.) or simulation["signal_metric"] != "mean"
            or simulation["solver"]["method"] != "BDF"
            or simulation["solver"]["viability_tolerance"] != 1e-4):
        raise ValueError("Pathway comparisons require the published 0–1800 s, 1 s mean and BDF tolerance 1e-4.")
    curves, gains, variants = [], [], []
    workers = min(8, os.cpu_count() or 1, len(fits))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fit, (curve, gain, variant) in zip(fits, pool.map(
            _calculate_fit, ((fit, config) for fit in fits),
        )):
            curves.extend(curve)
            gains.extend(gain)
            variants.extend(variant)
            print(f"[{model_name}] pathway comparisons: {fit.fit_id}", flush=True)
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
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in zip(TABLE_FILENAMES, (
        pd.DataFrame(curves), gain_table, pd.DataFrame(summary), pd.DataFrame(variants),
    )):
        if not np.isfinite(frame.select_dtypes(include="number").to_numpy()).all():
            raise ValueError(f"Nonfinite values in {filename}.")
        frame.to_csv(tables_dir / filename, index=False)

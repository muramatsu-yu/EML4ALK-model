#!/usr/bin/env python3
"""Simulate the accepted Hill ensemble using shared model and context definitions.

Exports per-fit signalling trajectories and both viability normalizations.
The dynamics tolerances come from the common pipeline configuration.
"""

from __future__ import annotations

from .paths import DYNAMICS_TOLERANCE
from .figures import save_figure
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .paths import (  # noqa: E402
    BASELINE_ENSEMBLE_OUTPUT,
    ensure_output_directories,
)


from .model_access import EXPECTED_FITS, model, reference_fits

VARIANTS = ("V1", "V3")
OBSERVABLES = ("total_pALK", "pAKT", "pERK", "PIP3")
OBSERVABLE_LABELS = {
    "total_pALK": "pALK",
    "pAKT": "pAKT",
    "pERK": "pERK",
    "PIP3": "PIP3",
}
TIME_SECONDS = np.arange(0.0, 1801.0, 1.0)
NEGATIVE_STATE_TOLERANCE = -1e-6


@dataclass(frozen=True)
class Condition:
    """One baseline signalling context represented by the current model."""

    name: str
    label: str
    with_hrg: bool
    alk_activity: float
    color: str
    linestyle: str


CONDITIONS = (
    Condition("untreated", "Untreated", False, 1.0, "#4d4d4d", "-"),
    Condition("hrg", "HRG", True, 1.0, "#2ca02c", "--"),
    Condition("alk_inhibition_50", "ALK inhibition 50%", False, 0.5, "#1f77b4", "-"),
    Condition("alk_inhibition_80", "ALK inhibition 80%", False, 0.2, "#08519c", "-"),
    Condition(
        "hrg_alk_inhibition_50",
        "HRG + ALK inhibition 50%",
        True,
        0.5,
        "#ff7f0e",
        "--",
    ),
    Condition(
        "hrg_alk_inhibition_80",
        "HRG + ALK inhibition 80%",
        True,
        0.2,
        "#d95f02",
        "--",
    ),
)


@dataclass(frozen=True)
class AcceptedFit:
    """Arrays required for one accepted ensemble member."""

    fit_id: str
    parameters: np.ndarray
    initial_values: np.ndarray
    b_pakt: float
    c_perk: float
    inhibitors: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-fits",
        type=int,
        default=None,
        help=(
            "Development-only limit. Omit for the scientific run, which requires "
            "all 42 accepted fits. Limited runs go to a separate output folder."
        ),
    )
    return parser.parse_args()


def load_model_equation() -> tuple[Any, Any, Any]:
    """Load the shared Hill equation and named species/parameter catalogues."""

    adapter = model()
    return adapter.module.DifferentialEquation, adapter.module.C, adapter.module.V


def load_accepted_fits(max_fits: int | None) -> list[AcceptedFit]:
    """Load validated upstream NPZ fits without converting species indices."""
    fits = reference_fits()
    if max_fits is not None:
        if not 1 <= max_fits <= len(fits):
            raise ValueError(f"--max-fits must be in 1..{len(fits)}")
        fits = fits[:max_fits]
    return [
        AcceptedFit(
            fit_id=f.fit_id,
            parameters=f.parameters.copy(),
            initial_values=f.initial_values.copy(),
            b_pakt=f.akt_coefficient / f.viability_intercept,
            c_perk=f.erk_coefficient / f.viability_intercept,
            inhibitors=f.inhibitor_constants,
        )
        for f in fits
    ]


def apply_context(parameters, initial_values, variant, condition, C, V):
    """Use the shared engine's variant and virtual-intervention definitions."""
    from ..perturbations import parameter_activity_map

    adapter = model()
    x, y0 = adapter.apply_variant(
        parameters, initial_values, variant, with_hrg=condition.with_hrg
    )
    activities, _ = parameter_activity_map(adapter, {"pALK": condition.alk_activity})
    for index, activity in activities.items():
        x[index] *= activity
    return x, y0


def extract_observables(state: np.ndarray, V: Any) -> np.ndarray:
    """Return the four agreed raw model observables in stable order."""

    total_palk = (
        state[V.pALK]
        + state[V.pALK_PI3K]
        + state[V.pALK_aPI3K]
        + state[V.pALK_Shc]
        + state[V.pALK_pShc]
    )
    return np.vstack((total_palk, state[V.pAKT], state[V.pERK], state[V.PIP3]))


def safe_linear_viability(
    pakt: float,
    perk: float,
    reference_pakt: float,
    reference_perk: float,
    b_pakt: float,
    c_perk: float,
) -> tuple[float, float, float]:
    """Evaluate the implemented unbounded linear viability ratio."""

    numerator = 1.0 + b_pakt * pakt + c_perk * perk
    denominator = 1.0 + b_pakt * reference_pakt + c_perk * reference_perk
    epsilon = 1e-10
    if 0.0 <= denominator < epsilon:
        denominator = epsilon
    elif -epsilon < denominator < 0.0:
        denominator = -epsilon
    return 100.0 * numerator / denominator, numerator, denominator


def simulate_ensemble(
    fits: list[AcceptedFit],
    equation_class: Any,
    C: Any,
    V: Any,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Solve all fit × variant × condition systems and retain four signals."""

    values = np.empty(
        (
            len(fits),
            len(VARIANTS),
            len(CONDITIONS),
            len(OBSERVABLES),
            len(TIME_SECONDS),
        ),
        dtype=float,
    )
    diagnostics: list[dict[str, object]] = []
    equation = equation_class(perturbation={})
    total = len(fits) * len(VARIANTS) * len(CONDITIONS)
    completed = 0

    for fit_index, fit in enumerate(fits):
        for variant_index, variant in enumerate(VARIANTS):
            for condition_index, condition in enumerate(CONDITIONS):
                x, y0 = apply_context(
                    fit.parameters,
                    fit.initial_values,
                    variant,
                    condition,
                    C,
                    V,
                )
                solution = solve_ivp(
                    equation.diffeq,
                    (float(TIME_SECONDS[0]), float(TIME_SECONDS[-1])),
                    y0,
                    args=tuple(x),
                    method="BDF",
                    t_eval=TIME_SECONDS,
                    atol=DYNAMICS_TOLERANCE,
                    rtol=DYNAMICS_TOLERANCE,
                )
                if not solution.success:
                    raise RuntimeError(
                        f"ODE solve failed for {fit.fit_id}, {variant}, {condition.name}: "
                        f"{solution.message}"
                    )
                if solution.y.shape != (V.NUM, len(TIME_SECONDS)):
                    raise RuntimeError(
                        f"Unexpected solution shape for {fit.fit_id}, {variant}, "
                        f"{condition.name}: {solution.y.shape}."
                    )
                if not np.all(np.isfinite(solution.y)):
                    raise RuntimeError(
                        f"Non-finite state for {fit.fit_id}, {variant}, {condition.name}."
                    )
                observable_values = extract_observables(solution.y, V)
                if not np.all(np.isfinite(observable_values)):
                    raise RuntimeError(
                        f"Non-finite observable for {fit.fit_id}, {variant}, {condition.name}."
                    )
                values[fit_index, variant_index, condition_index] = observable_values
                minimum_state = float(np.min(solution.y))
                diagnostics.append(
                    {
                        "fit_id": fit.fit_id,
                        "variant": variant,
                        "condition": condition.name,
                        "solver_success": True,
                        "n_time_points": int(solution.y.shape[1]),
                        "minimum_state": minimum_state,
                        "state_below_minus_1e_6": minimum_state
                        < NEGATIVE_STATE_TOLERANCE,
                        "n_function_evaluations": int(solution.nfev),
                        "n_jacobian_evaluations": int(solution.njev),
                        "n_lu_decompositions": int(solution.nlu),
                    }
                )
                completed += 1
                if completed % 30 == 0 or completed == total:
                    print(f"Completed {completed}/{total} ODE solves.", flush=True)
    return values, pd.DataFrame(diagnostics)


def metadata_columns(n_fits: int) -> dict[str, np.ndarray]:
    """Vectorized metadata for a fit × variant × condition × time table."""

    rows_per_fit = len(VARIANTS) * len(CONDITIONS) * len(TIME_SECONDS)
    return {
        "variant": np.tile(
            np.repeat(VARIANTS, len(CONDITIONS) * len(TIME_SECONDS)), n_fits
        ),
        "condition": np.tile(
            np.repeat([c.name for c in CONDITIONS], len(TIME_SECONDS)),
            n_fits * len(VARIANTS),
        ),
        "with_hrg": np.tile(
            np.repeat([c.with_hrg for c in CONDITIONS], len(TIME_SECONDS)),
            n_fits * len(VARIANTS),
        ),
        "alk_activity": np.tile(
            np.repeat([c.alk_activity for c in CONDITIONS], len(TIME_SECONDS)),
            n_fits * len(VARIANTS),
        ),
        "time_seconds": np.tile(TIME_SECONDS, n_fits * len(VARIANTS) * len(CONDITIONS)),
        "_rows_per_fit": np.asarray([rows_per_fit]),
    }


def build_fit_trajectory_table(
    values: np.ndarray, fits: list[AcceptedFit]
) -> pd.DataFrame:
    metadata = metadata_columns(len(fits))
    rows_per_fit = int(metadata.pop("_rows_per_fit")[0])
    data: dict[str, Any] = {
        "fit_id": np.repeat([fit.fit_id for fit in fits], rows_per_fit),
        **metadata,
    }
    for observable_index, observable in enumerate(OBSERVABLES):
        data[observable] = values[:, :, :, observable_index, :].reshape(-1)
    return pd.DataFrame(data)


def build_trajectory_summary(values: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for variant_index, variant in enumerate(VARIANTS):
        for condition_index, condition in enumerate(CONDITIONS):
            for observable_index, observable in enumerate(OBSERVABLES):
                ensemble = values[
                    :, variant_index, condition_index, observable_index, :
                ]
                mean = ensemble.mean(axis=0)
                std = ensemble.std(axis=0, ddof=0)
                rows.extend(
                    {
                        "variant": variant,
                        "condition": condition.name,
                        "with_hrg": condition.with_hrg,
                        "alk_activity": condition.alk_activity,
                        "observable": observable,
                        "time_seconds": time,
                        "n_fits": ensemble.shape[0],
                        "mean": mean_value,
                        "std_ddof0": std_value,
                    }
                    for time, mean_value, std_value in zip(TIME_SECONDS, mean, std)
                )
    return pd.DataFrame(rows)


def build_paired_trajectory_tables(
    values: np.ndarray, fits: list[AcceptedFit]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    differences = values[:, 1, :, :, :] - values[:, 0, :, :, :]
    rows_per_fit = len(CONDITIONS) * len(TIME_SECONDS)
    data: dict[str, Any] = {
        "fit_id": np.repeat([fit.fit_id for fit in fits], rows_per_fit),
        "condition": np.tile(
            np.repeat([c.name for c in CONDITIONS], len(TIME_SECONDS)), len(fits)
        ),
        "with_hrg": np.tile(
            np.repeat([c.with_hrg for c in CONDITIONS], len(TIME_SECONDS)), len(fits)
        ),
        "alk_activity": np.tile(
            np.repeat([c.alk_activity for c in CONDITIONS], len(TIME_SECONDS)),
            len(fits),
        ),
        "time_seconds": np.tile(TIME_SECONDS, len(fits) * len(CONDITIONS)),
    }
    for observable_index, observable in enumerate(OBSERVABLES):
        data[f"delta_{observable}_V3_minus_V1"] = differences[
            :, :, observable_index, :
        ].reshape(-1)
    fit_level = pd.DataFrame(data)

    summary_rows: list[dict[str, object]] = []
    for condition_index, condition in enumerate(CONDITIONS):
        for observable_index, observable in enumerate(OBSERVABLES):
            ensemble = differences[:, condition_index, observable_index, :]
            mean = ensemble.mean(axis=0)
            std = ensemble.std(axis=0, ddof=0)
            summary_rows.extend(
                {
                    "condition": condition.name,
                    "with_hrg": condition.with_hrg,
                    "alk_activity": condition.alk_activity,
                    "observable": observable,
                    "time_seconds": time,
                    "n_paired_fits": ensemble.shape[0],
                    "mean_delta_V3_minus_V1": mean_value,
                    "std_delta_ddof0": std_value,
                }
                for time, mean_value, std_value in zip(TIME_SECONDS, mean, std)
            )
    return fit_level, pd.DataFrame(summary_rows)


def build_viability_tables(
    values: np.ndarray, fits: list[AcceptedFit]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute fit-level viability using both agreed denominators."""

    untreated_index = next(i for i, c in enumerate(CONDITIONS) if c.name == "untreated")
    hrg_index = next(i for i, c in enumerate(CONDITIONS) if c.name == "hrg")
    pakt_index = OBSERVABLES.index("pAKT")
    perk_index = OBSERVABLES.index("pERK")
    rows: list[dict[str, object]] = []

    for fit_index, fit in enumerate(fits):
        for variant_index, variant in enumerate(VARIANTS):
            signal_means = values[fit_index, variant_index].mean(axis=-1)
            for condition_index, condition in enumerate(CONDITIONS):
                condition_pakt = float(signal_means[condition_index, pakt_index])
                condition_perk = float(signal_means[condition_index, perk_index])
                references = (
                    ("untreated", untreated_index),
                    (
                        "matched_background",
                        hrg_index if condition.with_hrg else untreated_index,
                    ),
                )
                for normalization, reference_index in references:
                    reference = CONDITIONS[reference_index]
                    reference_pakt = float(signal_means[reference_index, pakt_index])
                    reference_perk = float(signal_means[reference_index, perk_index])
                    viability, numerator, denominator = safe_linear_viability(
                        condition_pakt,
                        condition_perk,
                        reference_pakt,
                        reference_perk,
                        fit.b_pakt,
                        fit.c_perk,
                    )
                    rows.append(
                        {
                            "fit_id": fit.fit_id,
                            "variant": variant,
                            "condition": condition.name,
                            "with_hrg": condition.with_hrg,
                            "alk_activity": condition.alk_activity,
                            "normalization": normalization,
                            "reference_condition": reference.name,
                            "mean_pAKT": condition_pakt,
                            "mean_pERK": condition_perk,
                            "reference_mean_pAKT": reference_pakt,
                            "reference_mean_pERK": reference_perk,
                            "b_pAKT": fit.b_pakt,
                            "c_pERK": fit.c_perk,
                            "linear_score_numerator": numerator,
                            "linear_score_denominator": denominator,
                            "viability_percent": viability,
                        }
                    )

    fit_level = pd.DataFrame(rows)
    summary = fit_level.groupby(
        [
            "variant",
            "condition",
            "with_hrg",
            "alk_activity",
            "normalization",
            "reference_condition",
        ],
        sort=False,
        as_index=False,
    )["viability_percent"].agg(
        n_fits="count",
        mean="mean",
        std_ddof0=lambda x: float(np.std(x, ddof=0)),
        minimum="min",
        maximum="max",
    )

    paired = fit_level.pivot(
        index=[
            "fit_id",
            "condition",
            "with_hrg",
            "alk_activity",
            "normalization",
            "reference_condition",
        ],
        columns="variant",
        values="viability_percent",
    ).reset_index()
    paired.columns.name = None
    paired = paired.rename(columns={"V1": "viability_V1", "V3": "viability_V3"})
    paired["delta_viability_V3_minus_V1"] = (
        paired["viability_V3"] - paired["viability_V1"]
    )
    paired_summary = paired.groupby(
        [
            "condition",
            "with_hrg",
            "alk_activity",
            "normalization",
            "reference_condition",
        ],
        sort=False,
        as_index=False,
    )["delta_viability_V3_minus_V1"].agg(
        n_paired_fits="count",
        mean_delta="mean",
        std_delta_ddof0=lambda x: float(np.std(x, ddof=0)),
        minimum_delta="min",
        maximum_delta="max",
    )
    return fit_level, summary, paired, paired_summary


def plot_trajectories(values: np.ndarray, output_dir: Path) -> None:
    minutes = TIME_SECONDS / 60.0
    ylabels = {
        "total_pALK": "pALK (model units)",
        "pAKT": "pAKT (model units)",
        "pERK": "pERK (model units)",
        "PIP3": "PIP3 (model units)",
    }
    for variant_index, variant in enumerate(VARIANTS):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for observable_index, (observable, ax) in enumerate(
            zip(OBSERVABLES, axes.flat)
        ):
            for condition_index, condition in enumerate(CONDITIONS):
                ensemble = values[
                    :, variant_index, condition_index, observable_index, :
                ]
                mean = ensemble.mean(axis=0)
                std = ensemble.std(axis=0, ddof=0)
                ax.fill_between(
                    minutes,
                    mean - std,
                    mean + std,
                    color=condition.color,
                    alpha=0.12,
                    linewidth=0,
                )
                ax.plot(
                    minutes,
                    mean,
                    color=condition.color,
                    linestyle=condition.linestyle,
                    linewidth=1.8,
                    label=condition.label,
                )
            ax.set_title(OBSERVABLE_LABELS[observable])
            ax.set_xlabel("Time (min)")
            ax.set_ylabel(ylabels[observable])
            ax.grid(alpha=0.25)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        fig.suptitle(
            f"{variant}: baseline ensemble mean ± SD ({values.shape[0]} accepted fits)"
        )
        fig.tight_layout(rect=(0, 0.10, 1, 0.96))
        for suffix in ("png", "pdf"):
            save_figure(
                fig,
                output_dir / f"baseline_trajectories_{variant}.{suffix}",
                dpi=400,
                bbox_inches="tight",
            )
        plt.close(fig)

    differences = values[:, 1] - values[:, 0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for observable_index, (observable, ax) in enumerate(zip(OBSERVABLES, axes.flat)):
        for condition_index, condition in enumerate(CONDITIONS):
            ensemble = differences[:, condition_index, observable_index, :]
            mean = ensemble.mean(axis=0)
            std = ensemble.std(axis=0, ddof=0)
            ax.fill_between(
                minutes,
                mean - std,
                mean + std,
                color=condition.color,
                alpha=0.12,
                linewidth=0,
            )
            ax.plot(
                minutes,
                mean,
                color=condition.color,
                linestyle=condition.linestyle,
                linewidth=1.8,
                label=condition.label,
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_title(OBSERVABLE_LABELS[observable])
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("V3 − V1 (model units)")
        ax.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Paired V3 − V1 trajectories: ensemble mean ± SD")
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"paired_v3_minus_v1_trajectories.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_viability(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    condition_names = [condition.name for condition in CONDITIONS]
    condition_labels = [condition.label for condition in CONDITIONS]
    x = np.arange(len(CONDITIONS), dtype=float)
    offsets = {"V1": -0.10, "V3": 0.10}
    colors = {"V1": "#377eb8", "V3": "#e41a1c"}

    for ax, normalization in zip(axes, ("untreated", "matched_background")):
        subset = summary[summary["normalization"] == normalization]
        for variant in VARIANTS:
            indexed = subset[subset["variant"] == variant].set_index("condition")
            means = indexed.loc[condition_names, "mean"].to_numpy(float)
            std = indexed.loc[condition_names, "std_ddof0"].to_numpy(float)
            ax.errorbar(
                x + offsets[variant],
                means,
                yerr=std,
                marker="o",
                linestyle="none",
                markersize=5,
                linewidth=1.5,
                capsize=3,
                color=colors[variant],
                label=variant,
            )
        ax.axhline(100.0, color="black", linewidth=0.8, alpha=0.6)
        title = (
            "Normalization: untreated control"
            if normalization == "untreated"
            else "Normalization: matched background (untreated or HRG-only)"
        )
        ax.set_title(title)
        ax.set_ylabel("Viability (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    axes[-1].set_xticks(x, condition_labels, rotation=25, ha="right")
    n_fits = int(summary["n_fits"].max())
    fig.suptitle(
        f"Existing linear viability model: ensemble mean ± SD ({n_fits} accepted fits)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for suffix in ("png", "pdf"):
        save_figure(
            fig,
            output_dir / f"baseline_viability_normalizations.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    ensure_output_directories()
    limited_run = args.max_fits is not None
    output_dir = (
        BASELINE_ENSEMBLE_OUTPUT
        if not limited_run
        else BASELINE_ENSEMBLE_OUTPUT.parent
        / f"baseline_ensemble_smoke_{args.max_fits}_fits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    equation_class, C, V = load_model_equation()
    fits = load_accepted_fits(args.max_fits)
    if not limited_run and len(fits) != EXPECTED_FITS:
        raise RuntimeError("A full scientific run requires all 42 accepted fits.")
    print(
        f"Step 2: {len(fits)} fits × {len(VARIANTS)} variants × "
        f"{len(CONDITIONS)} conditions.",
        flush=True,
    )

    values, diagnostics = simulate_ensemble(fits, equation_class, C, V)
    fit_trajectories = build_fit_trajectory_table(values, fits)
    trajectory_summary = build_trajectory_summary(values)
    paired_trajectories, paired_trajectory_summary = build_paired_trajectory_tables(
        values, fits
    )
    viability, viability_summary, paired_viability, paired_viability_summary = (
        build_viability_tables(values, fits)
    )

    fit_trajectories.to_csv(
        output_dir / "fit_level_trajectories.csv.gz",
        index=False,
        compression="gzip",
    )
    trajectory_summary.to_csv(
        output_dir / "ensemble_trajectory_summary.csv", index=False
    )
    paired_trajectories.to_csv(
        output_dir / "paired_v3_minus_v1_trajectories.csv.gz",
        index=False,
        compression="gzip",
    )
    paired_trajectory_summary.to_csv(
        output_dir / "paired_v3_minus_v1_trajectory_summary.csv", index=False
    )
    viability.to_csv(output_dir / "viability_by_fit.csv", index=False)
    viability_summary.to_csv(output_dir / "viability_summary.csv", index=False)
    paired_viability.to_csv(
        output_dir / "paired_v3_minus_v1_viability.csv", index=False
    )
    paired_viability_summary.to_csv(
        output_dir / "paired_v3_minus_v1_viability_summary.csv", index=False
    )
    diagnostics.to_csv(output_dir / "solver_diagnostics.csv", index=False)

    plot_trajectories(values, output_dir)
    plot_viability(viability_summary, output_dir)

    print(f"Step 2 outputs written to: {output_dir}")
    if limited_run:
        print("This limited-fit run is for development only; rerun without --max-fits.")
    else:
        print("Full 42-fit baseline ensemble completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

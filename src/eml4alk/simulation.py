"""Shared ODE engine and dose-response, target-pair, and time-course simulations."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .drug_prediction import rank_within_fits, target_pairs
from .perturbations import PredictionScenario, parameter_activity_map


PROTEIN_INTEGRAL_POOLS = {
    "phosphorylated_ALK_total": (
        "pALK", "pALK_PI3K", "pALK_aPI3K", "pALK_Shc", "pALK_pShc",
    ),
    "pALK": ("pALK",),
    "PI3K_bound_pALK": ("pALK_PI3K", "pALK_aPI3K"),
    "Shc_bound_pALK": ("pALK_Shc", "pALK_pShc"),
    "pAKT": ("pAKT",),
    "pERK": ("pERK",),
}


class SimulationError(RuntimeError):
    """Raised when an ODE solve fails or produces invalid output."""


@dataclass(frozen=True)
class SolverSettings:
    """ODE integration settings."""

    start_seconds: float
    end_seconds: float
    step_seconds: float
    method: str
    relative_tolerance: float
    absolute_tolerance: float

    @property
    def time_points(self) -> np.ndarray:
        count = int(round((self.end_seconds - self.start_seconds) / self.step_seconds))
        points = self.start_seconds + np.arange(count + 1, dtype=float) * self.step_seconds
        if not np.isclose(points[-1], self.end_seconds):
            raise ValueError("Simulation interval must be divisible by step_seconds.")
        return points


@dataclass(frozen=True)
class TimeCourses:
    """Baseline concentrations with axes (fit, variant, species, time)."""

    model: str
    fit_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    variants: tuple[str, ...]
    species: tuple[str, ...]
    time_seconds: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class Condition:
    """One directly represented row-group condition from the tidy dataset."""

    drug: str
    with_hrg: bool
    with_fixed_lor: bool
    variant: str
    concentration: float

    def __post_init__(self) -> None:
        if self.drug not in {"ERL", "SAP", "LOR", "MEKi", "AKTVIII"}:
            raise ValueError(f"Unsupported drug: {self.drug!r}")
        if self.variant not in {"V1", "V3"}:
            raise ValueError(f"Unsupported variant: {self.variant!r}")
        if not np.isfinite(self.concentration) or self.concentration < 0:
            raise ValueError("Drug concentration must be finite and non-negative.")
        if self.drug == "LOR" and self.with_fixed_lor:
            raise ValueError("A LOR concentration series cannot also use fixed LOR.")

    def control(self) -> "Condition":
        """Return the zero-series-dose control with modifiers unchanged."""

        return Condition(
            drug=self.drug,
            with_hrg=self.with_hrg,
            with_fixed_lor=self.with_fixed_lor,
            variant=self.variant,
            concentration=0.0,
        )


@dataclass(frozen=True)
class SignalSummary:
    """Mean pAKT and pERK signals used by the fitted viability equation."""

    akt: float
    erk: float


@dataclass
class ModelAdapter:
    """Uniform adapter over the generated Hill and mass-action packages."""

    name: str
    module: Any
    equation: Any

    @classmethod
    def load(cls, name: str) -> "ModelAdapter":
        if name not in {"hill", "mass_action"}:
            raise ValueError(f"Unsupported model: {name!r}")
        module = importlib.import_module(f"models.{name}")
        adapter = cls(
            name=name,
            module=module,
            equation=module.DifferentialEquation(perturbation=None),
        )
        adapter._validate_definition()
        return adapter

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(self.module.C.NAMES)

    @property
    def species_names(self) -> tuple[str, ...]:
        return tuple(self.module.V.NAMES)

    @property
    def estimated_parameter_names(self) -> tuple[str, ...]:
        return tuple(self.module.ESTIMATED_PARAMETER_NAMES)

    @property
    def estimated_initial_names(self) -> tuple[str, ...]:
        return tuple(self.module.ESTIMATED_INITIAL_NAMES)

    @property
    def estimated_parameter_indices(self) -> np.ndarray:
        return np.asarray(
            [self.parameter_names.index(name) for name in self.estimated_parameter_names],
            dtype=int,
        )

    @property
    def estimated_initial_indices(self) -> np.ndarray:
        return np.asarray(
            [self.species_names.index(name) for name in self.estimated_initial_names],
            dtype=int,
        )

    def parameter_index(self, name: str) -> int:
        try:
            return self.parameter_names.index(name)
        except ValueError as exc:
            raise ValueError(f"Model {self.name!r} has no parameter {name!r}.") from exc

    def species_index(self, name: str) -> int:
        try:
            return self.species_names.index(name)
        except ValueError as exc:
            raise ValueError(f"Model {self.name!r} has no species {name!r}.") from exc

    def default_parameters(self) -> np.ndarray:
        return np.asarray(self.module.param_values(), dtype=float)

    def default_initial_values(self) -> np.ndarray:
        return np.asarray(self.module.initial_values(), dtype=float)

    def apply_constraints(self, parameters: np.ndarray) -> np.ndarray:
        return self.module.apply_constraints(np.asarray(parameters, dtype=float))

    def assemble_free_values(self, free_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Expand fitted independent values into full constrained arrays."""

        values = np.asarray(free_values, dtype=float)
        n_parameters = len(self.estimated_parameter_names)
        n_initials = len(self.estimated_initial_names)
        if values.shape != (n_parameters + n_initials,):
            raise ValueError(
                f"Expected {n_parameters + n_initials} free values, got {values.shape}."
            )
        parameters = self.default_parameters()
        initials = self.default_initial_values()
        parameters[self.estimated_parameter_indices] = values[:n_parameters]
        initials[self.estimated_initial_indices] = values[n_parameters:]
        return self.apply_constraints(parameters), initials

    def free_values(self, parameters: np.ndarray, initials: np.ndarray) -> np.ndarray:
        """Extract independent fitted values in the documented stable order."""

        parameters = np.asarray(parameters, dtype=float)
        initials = np.asarray(initials, dtype=float)
        self.validate_arrays(parameters, initials)
        return np.concatenate(
            (parameters[self.estimated_parameter_indices], initials[self.estimated_initial_indices])
        )

    def apply_variant(
        self,
        parameters: np.ndarray,
        initials: np.ndarray,
        variant: str,
        *,
        with_hrg: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply model-specific V1/V3 switches and optional HRG stimulation."""

        if variant not in self.module.VARIANT_ZERO_PARAMETERS:
            raise ValueError(f"Unsupported variant: {variant!r}")
        context_parameters = self.apply_constraints(parameters)
        context_initials = np.asarray(initials, dtype=float).copy()
        self.validate_arrays(context_parameters, context_initials)
        for name in self.module.VARIANT_ZERO_PARAMETERS[variant]:
            context_parameters[self.parameter_index(name)] = 0.0
        if variant == "V3":
            context_initials[self.species_index("ErbB2_3")] += context_initials[
                self.species_index("V3_ErbB")
            ]
        if with_hrg:
            context_initials[self.species_index("GF2")] += context_initials[
                self.species_index("HRG")
            ]
        return context_parameters, context_initials

    def rhs(self, time: float, state: np.ndarray, parameters: np.ndarray) -> list[float]:
        return self.equation.diffeq(time, state, *tuple(parameters))

    def validate_arrays(self, parameters: np.ndarray, initials: np.ndarray) -> None:
        if np.asarray(parameters).shape != (len(self.parameter_names),):
            raise ValueError(
                f"Model {self.name} expects {len(self.parameter_names)} parameters."
            )
        if np.asarray(initials).shape != (len(self.species_names),):
            raise ValueError(f"Model {self.name} expects {len(self.species_names)} initials.")
        if not np.all(np.isfinite(parameters)) or not np.all(np.isfinite(initials)):
            raise ValueError("Model parameters and initial values must be finite.")

    def _validate_definition(self) -> None:
        parameters = self.default_parameters()
        initials = self.default_initial_values()
        self.validate_arrays(parameters, initials)
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError(f"Model {self.name} contains duplicate parameter names.")
        if len(set(self.species_names)) != len(self.species_names):
            raise ValueError(f"Model {self.name} contains duplicate species names.")
        if not set(self.estimated_parameter_names).issubset(self.parameter_names):
            raise ValueError(f"Model {self.name} has unknown fitted parameter names.")
        if not set(self.estimated_initial_names).issubset(self.species_names):
            raise ValueError(f"Model {self.name} has unknown fitted initial names.")


class SimulationEngine:
    """ODE and viability calculations shared by all analysis stages."""

    def __init__(
        self,
        model: ModelAdapter,
        settings: SolverSettings,
        *,
        fixed_lor_concentration: float,
    ) -> None:
        self.model = model
        self.settings = settings
        self.fixed_lor_concentration = float(fixed_lor_concentration)
        if self.fixed_lor_concentration < 0:
            raise ValueError("Fixed LOR concentration cannot be negative.")

    @classmethod
    def from_config(
        cls,
        model: ModelAdapter,
        config: Mapping[str, Any],
        *,
        profile: str,
    ) -> "SimulationEngine":
        if profile not in {"viability", "dynamics"}:
            raise ValueError(f"Unknown solver profile: {profile!r}")
        simulation = config["simulation"]
        solver = simulation["solver"]
        tolerance = float(solver[f"{profile}_tolerance"])
        settings = SolverSettings(
            start_seconds=float(simulation["start_seconds"]),
            end_seconds=float(simulation["end_seconds"]),
            step_seconds=float(simulation["step_seconds"]),
            method=str(solver["method"]),
            relative_tolerance=tolerance,
            absolute_tolerance=tolerance,
        )
        return cls(
            model,
            settings,
            fixed_lor_concentration=float(
                config["training_conditions"]["fixed_lorlatinib_concentration"]
            ),
        )

    def solve_context(
        self,
        parameters: np.ndarray,
        initial_values: np.ndarray,
        *,
        variant: str,
        with_hrg: bool,
        parameter_activities: Mapping[int, float] | None = None,
        time_points: np.ndarray | None = None,
    ) -> Any:
        """Apply biological context and solve the ODE with explicit settings."""

        context_parameters, context_initials = self.model.apply_variant(
            parameters,
            initial_values,
            variant,
            with_hrg=with_hrg,
        )
        if parameter_activities:
            for index, activity in parameter_activities.items():
                if index < 0 or index >= len(context_parameters):
                    raise ValueError(f"Parameter activity index is out of range: {index}")
                if not 0 <= float(activity) <= 1:
                    raise ValueError(f"Parameter activity must lie in [0, 1]: {activity}")
                context_parameters[index] *= float(activity)
        time_points = (self.settings.time_points if time_points is None
                       else np.asarray(time_points, dtype=float))
        if (time_points.ndim != 1 or len(time_points) < 2
                or not np.all(np.isfinite(time_points)) or not np.all(np.diff(time_points) > 0)
                or not np.allclose(time_points[[0, -1]],
                                   [self.settings.start_seconds, self.settings.end_seconds],
                                   rtol=0, atol=1e-12)):
            raise ValueError("Output times must increase across the configured simulation interval.")
        try:
            solution = solve_ivp(
                lambda time, state: self.model.rhs(time, state, context_parameters),
                (time_points[0], time_points[-1]),
                context_initials,
                method=self.settings.method,
                t_eval=time_points,
                rtol=self.settings.relative_tolerance,
                atol=self.settings.absolute_tolerance,
            )
        except (ValueError, FloatingPointError) as exc:
            raise SimulationError(f"ODE solver rejected the model state: {exc}") from exc
        if not solution.success:
            raise SimulationError(f"ODE solve failed: {solution.message}")
        if solution.y.shape != (len(self.model.species_names), len(time_points)):
            raise SimulationError(f"Unexpected ODE output shape: {solution.y.shape}")
        if not np.all(np.isfinite(solution.y)):
            raise SimulationError("ODE solve returned non-finite concentrations.")
        # Retain exactly the parameters used by the solver for flux evaluation.
        solution.context_parameters = context_parameters.copy()
        return solution

    def prepare_training_condition(
        self,
        parameters: np.ndarray,
        inhibitor_constants: Mapping[str, float],
        condition: Condition,
    ) -> tuple[np.ndarray, float]:
        """Apply experimental inhibitors and return parameters plus AKT factor."""

        modified = self.model.apply_constraints(parameters)

        def constant(name: str) -> float:
            if name not in inhibitor_constants:
                raise ValueError(f"Missing fitted inhibition constant for {name}.")
            value = float(inhibitor_constants[name])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid inhibition constant for {name}: {value}")
            return value

        if condition.drug == "ERL":
            factor = 1.0 + constant("ERL") * condition.concentration
            modified[self.model.parameter_index("kf3")] /= factor
            modified[self.model.parameter_index("kf6")] /= factor
        elif condition.drug == "SAP":
            factor = 1.0 + constant("SAP") * condition.concentration
            modified[self.model.parameter_index("kf12")] /= factor
            modified[self.model.parameter_index("kf15")] /= factor
        elif condition.drug == "MEKi":
            factor = 1.0 + constant("MEKi") * condition.concentration
            modified[self.model.parameter_index("V39")] /= factor

        lor_concentration = 0.0
        if condition.drug == "LOR":
            lor_concentration = condition.concentration
        elif condition.with_fixed_lor:
            lor_concentration = self.fixed_lor_concentration
        if lor_concentration > 0:
            factor = 1.0 + constant("LOR") * lor_concentration
            if condition.variant == "V1":
                names = ("k20_V1", "k23_V1")
            else:
                names = ("k20_V3", "k23_V3")
            for name in names:
                modified[self.model.parameter_index(name)] /= factor

        akt_factor = 1.0
        if condition.drug == "AKTVIII":
            akt_factor += constant("AKTVIII") * condition.concentration
        return modified, akt_factor

    def solve_training_condition(
        self,
        parameters: np.ndarray,
        initial_values: np.ndarray,
        inhibitor_constants: Mapping[str, float],
        condition: Condition,
    ) -> tuple[Any, float]:
        modified, akt_factor = self.prepare_training_condition(
            parameters, inhibitor_constants, condition
        )
        solution = self.solve_context(
            modified,
            initial_values,
            variant=condition.variant,
            with_hrg=condition.with_hrg,
        )
        return solution, akt_factor

    def summarize_signals(
        self,
        solution: Any,
        *,
        readout_activities: Mapping[int, float] | None = None,
    ) -> SignalSummary:
        """Return the fitted time-point mean, with optional terminal inhibition."""

        akt_index = self.model.species_index("pAKT")
        erk_index = self.model.species_index("pERK")
        akt = float(np.mean(solution.y[akt_index]))
        erk = float(np.mean(solution.y[erk_index]))
        if readout_activities:
            akt *= float(readout_activities.get(akt_index, 1.0))
            erk *= float(readout_activities.get(erk_index, 1.0))
        return SignalSummary(akt=akt, erk=erk)

    @staticmethod
    def viability_from_summaries(
        drug: SignalSummary,
        control: SignalSummary,
        *,
        intercept: int,
        akt_coefficient: float,
        erk_coefficient: float,
        akt_inhibition_factor: float = 1.0,
    ) -> float:
        """Convert drug/control summaries to normalized viability percent."""

        if intercept not in {-1, 1}:
            raise ValueError("Viability intercept must be +1 or -1.")
        if akt_coefficient < 0 or erk_coefficient < 0:
            raise ValueError("Viability coefficients must be non-negative.")
        if akt_inhibition_factor <= 0:
            raise ValueError("AKT inhibition factor must be positive.")
        numerator = (
            intercept
            + akt_coefficient * drug.akt / akt_inhibition_factor
            + erk_coefficient * drug.erk
        )
        denominator = (
            intercept + akt_coefficient * control.akt + erk_coefficient * control.erk
        )
        return float(numerator / denominator * 100.0)

    def validate_fit(self, fit: Any) -> None:
        """Ensure a parameter set matches the executable model exactly."""

        if fit.model != self.model.name:
            raise ValueError(f"Fit model {fit.model!r} does not match {self.model.name!r}.")
        if tuple(fit.parameter_names) != self.model.parameter_names:
            raise ValueError("Fit parameter names/order do not match the executable model.")
        if tuple(fit.species_names) != self.model.species_names:
            raise ValueError("Fit species names/order do not match the executable model.")
        self.model.validate_arrays(fit.parameters, fit.initial_values)

    def condition_signals(
        self,
        fit: Any,
        condition: Condition,
        *,
        control_cache: dict[tuple[str, bool, bool, str], Any] | None = None,
    ) -> tuple[SignalSummary, SignalSummary, float]:
        """Simulate one training point and its modifier-matched zero-dose control."""

        self.validate_fit(fit)
        inhibitor_constants = fit.inhibitor_constants
        cache_key = (
            condition.drug,
            condition.with_hrg,
            condition.with_fixed_lor,
            condition.variant,
        )
        cache = control_cache if control_cache is not None else {}
        if cache_key not in cache:
            control_solution, _ = self.solve_training_condition(
                fit.parameters,
                fit.initial_values,
                inhibitor_constants,
                condition.control(),
            )
            cache[cache_key] = control_solution
        drug_solution, akt_factor = self.solve_training_condition(
            fit.parameters,
            fit.initial_values,
            inhibitor_constants,
            condition,
        )
        return (
            self.summarize_signals(drug_solution),
            self.summarize_signals(cache[cache_key]),
            akt_factor,
        )


def simulate_pair_predictions(
    *,
    engine: Any,
    fits: Sequence[Any],
    variants: Sequence[str],
    scenarios: Sequence[PredictionScenario],
    pair_activity_fraction: float,
    rank_method: str = "average",
) -> pd.DataFrame:
    """Simulate configured target-pair inhibition and rank predictions within fits."""

    if not 0 < pair_activity_fraction < 1:
        raise ValueError("pair_activity_fraction must lie between 0 and 1.")
    rows: list[dict[str, object]] = []
    for fit in fits:
        engine.validate_fit(fit)
        for variant in variants:
            for scenario in scenarios:
                control_solution = engine.solve_context(
                    fit.parameters,
                    fit.initial_values,
                    variant=variant,
                    with_hrg=scenario.with_hrg,
                )
                control_summary = engine.summarize_signals(control_solution)
                for target_a, target_b in target_pairs(scenario):
                    activities: dict[str, float] = {}
                    if scenario.alk_inhibition > 0:
                        activities["pALK"] = scenario.alk_activity
                    activities[target_a] = pair_activity_fraction
                    activities[target_b] = pair_activity_fraction
                    parameter_activities, readout_activities = parameter_activity_map(
                        engine.model, activities
                    )
                    drug_solution = engine.solve_context(
                        fit.parameters,
                        fit.initial_values,
                        variant=variant,
                        with_hrg=scenario.with_hrg,
                        parameter_activities=parameter_activities,
                    )
                    drug_summary = engine.summarize_signals(
                        drug_solution, readout_activities=readout_activities
                    )
                    viability = engine.viability_from_summaries(
                        drug_summary,
                        control_summary,
                        intercept=fit.viability_intercept,
                        akt_coefficient=fit.akt_coefficient,
                        erk_coefficient=fit.erk_coefficient,
                    )
                    if not np.isfinite(viability):
                        raise ValueError(
                            f"Non-finite viability for {fit.fit_id}, {variant}, "
                            f"{scenario.name}, {target_a}+{target_b}."
                        )
                    rows.append(
                        {
                            "model": fit.model,
                            "fit_id": fit.fit_id,
                            "seed": fit.seed,
                            "variant": variant,
                            "scenario": scenario.name,
                            "with_hrg": scenario.with_hrg,
                            "base_alk_inhibition": scenario.alk_inhibition,
                            "target_a": target_a,
                            "target_b": target_b,
                            "target_a_inhibition": 1.0 - activities[target_a],
                            "target_b_inhibition": 1.0 - activities[target_b],
                            "predicted_viability": viability,
                        }
                    )
    return rank_within_fits(pd.DataFrame(rows), method=rank_method)


def simulate_dose_responses(
    *,
    engine: Any,
    fits: Sequence[Any],
    processed_data: pd.DataFrame,
) -> pd.DataFrame:
    """Predict viability at every measured concentration for accepted fits."""

    required = {
        "drug",
        "with_hrg",
        "with_fixed_lor",
        "variant",
        "concentration",
    }
    missing = required - set(processed_data.columns)
    if missing:
        raise ValueError(f"Processed data is missing columns: {sorted(missing)}")
    condition_keys = ["drug", "with_hrg", "with_fixed_lor", "variant"]
    curve_points = []
    for key, group in processed_data.groupby(condition_keys, sort=False):
        concentrations = np.unique(np.concatenate([
            np.logspace(-2, 2, 30), group["concentration"].to_numpy(float),
        ]))
        curve_points.append(pd.DataFrame({
            **dict(zip(condition_keys, key)), "concentration": concentrations,
        }))
    prediction_points = (pd.concat(curve_points, ignore_index=True) if curve_points
                         else processed_data)
    rows: list[dict[str, object]] = []
    for fit in fits:
        engine.validate_fit(fit)
        control_cache: dict[tuple[str, bool, bool, str], Any] = {}
        for point in prediction_points.itertuples(index=False):
            condition = Condition(
                drug=str(point.drug),
                with_hrg=bool(point.with_hrg),
                with_fixed_lor=bool(point.with_fixed_lor),
                variant=str(point.variant),
                concentration=float(point.concentration),
            )
            if condition.concentration == 0:
                viability = 100.0
            else:
                drug, control, akt_factor = engine.condition_signals(
                    fit, condition, control_cache=control_cache
                )
                viability = engine.viability_from_summaries(
                    drug,
                    control,
                    intercept=fit.viability_intercept,
                    akt_coefficient=fit.akt_coefficient,
                    erk_coefficient=fit.erk_coefficient,
                    akt_inhibition_factor=akt_factor,
                )
            rows.append(
                {
                    "model": fit.model,
                    "fit_id": fit.fit_id,
                    "seed": fit.seed,
                    "drug": condition.drug,
                    "with_hrg": condition.with_hrg,
                    "with_fixed_lor": condition.with_fixed_lor,
                    "variant": condition.variant,
                    "concentration": condition.concentration,
                    "predicted_viability": viability,
                }
            )
    return pd.DataFrame(rows)


def simulate_time_courses(
    *,
    engine: SimulationEngine,
    fits: Sequence[Any],
    variants: Sequence[str],
    time_step_seconds: float | None = None,
) -> tuple[TimeCourses, pd.DataFrame]:
    """Return baseline trajectories and protein integrals for each fitted variant.

    Output sampling is independent of the fixed grid used for fitted means.
    Protein pools use trapezoidal integration of these same sampled concentrations,
    converting concentration × seconds to concentration × minutes.
    """

    step = engine.settings.step_seconds if time_step_seconds is None else float(time_step_seconds)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Time-course step_seconds must be finite and positive.")
    start, end = engine.settings.start_seconds, engine.settings.end_seconds
    count = int(np.ceil((end - start) / step))
    time_points = np.unique(np.minimum(start + np.arange(count + 1) * step, end))
    integral_records: list[dict[str, object]] = []
    species_names = ("pALK", "pERK", "pAKT")
    species_indices = [engine.model.species_index(name) for name in species_names]
    values = np.empty((len(fits), len(variants), len(species_names), len(time_points)))
    for variant_index, variant in enumerate(variants):
        for fit_index, fit in enumerate(fits):
            engine.validate_fit(fit)
            solution = engine.solve_context(
                fit.parameters, fit.initial_values,
                variant=variant, with_hrg=False, time_points=time_points,
            )
            values[fit_index, variant_index] = solution.y[species_indices]
            for metric, pool in PROTEIN_INTEGRAL_POOLS.items():
                indices = [engine.model.species_index(name) for name in pool]
                signal = solution.y[indices].sum(axis=0)
                integral = float(np.trapezoid(signal, x=time_points) / 60.0)
                if not np.isfinite(integral):
                    raise SimulationError(f"Non-finite {metric} integral for {fit.fit_id}, {variant}.")
                integral_records.append({
                    "model": fit.model, "fit_id": fit.fit_id, "seed": fit.seed,
                    "variant": variant, "scenario": "baseline", "metric": metric,
                    "integral": integral,
                    "start_seconds": float(time_points[0]),
                    "end_seconds": float(time_points[-1]),
                })
    time_courses = TimeCourses(
        model=engine.model.name,
        fit_ids=tuple(fit.fit_id for fit in fits),
        seeds=tuple(fit.seed for fit in fits),
        variants=tuple(variants),
        species=species_names,
        time_seconds=time_points,
        values=values,
    )
    protein_integrals = pd.DataFrame(integral_records, columns=[
        "model", "fit_id", "seed", "variant", "scenario", "metric", "integral",
        "start_seconds", "end_seconds",
    ])
    return time_courses, protein_integrals

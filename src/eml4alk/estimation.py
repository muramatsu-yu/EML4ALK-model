"""Nested viability fitting and differential-evolution parameter estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize


@dataclass(frozen=True)
class ViabilityCoefficients:
    """Coefficients of the normalized linear viability equation.

    The intercept is constrained to either +1 or -1. AKT and ERK
    coefficients are non-negative.
    """

    intercept: int
    akt: float
    erk: float
    rmse: float


def predict_linear_viability(
    drug_akt: np.ndarray,
    drug_erk: np.ndarray,
    control_akt: np.ndarray,
    control_erk: np.ndarray,
    akt_inhibition_factors: np.ndarray,
    *,
    intercept: int,
    akt_coefficient: float,
    erk_coefficient: float,
) -> np.ndarray:
    """Evaluate normalized linear viability for arrays of signal summaries."""

    drug_akt = np.asarray(drug_akt, dtype=float)
    drug_erk = np.asarray(drug_erk, dtype=float)
    control_akt = np.asarray(control_akt, dtype=float)
    control_erk = np.asarray(control_erk, dtype=float)
    factors = np.asarray(akt_inhibition_factors, dtype=float)
    if not (
        drug_akt.shape
        == drug_erk.shape
        == control_akt.shape
        == control_erk.shape
        == factors.shape
    ):
        raise ValueError("Signal and AKT-inhibition arrays must have identical shapes.")
    if intercept not in {-1, 1}:
        raise ValueError("The viability intercept must be +1 or -1.")
    if akt_coefficient < 0 or erk_coefficient < 0:
        raise ValueError("Viability signal coefficients must be non-negative.")
    if np.any(factors <= 0):
        raise ValueError("AKT inhibition factors must be positive.")

    numerator = (
        intercept
        + akt_coefficient * (drug_akt / factors)
        + erk_coefficient * drug_erk
    )
    denominator = intercept + akt_coefficient * control_akt + erk_coefficient * control_erk
    return numerator / denominator * 100.0


def _finite_rmse(predicted: np.ndarray, target: np.ndarray) -> float:
    if predicted.shape != target.shape or predicted.size == 0:
        raise ValueError("Predicted and target viability arrays must be non-empty and aligned.")
    if not np.all(np.isfinite(predicted)):
        return float("inf")
    return float(np.sqrt(np.mean(np.square(predicted - target))))


def fit_viability_coefficients(
    drug_akt: np.ndarray,
    drug_erk: np.ndarray,
    control_akt: np.ndarray,
    control_erk: np.ndarray,
    target_viability: np.ndarray,
    akt_inhibition_factors: np.ndarray | None = None,
) -> ViabilityCoefficients:
    """Fit the nested viability coefficients for fixed ODE simulations.

    Both intercept signs are optimized with L-BFGS-B and non-negative AKT/ERK
    coefficients. The solution with the lower objective value is returned.
    """

    arrays = [
        np.asarray(drug_akt, dtype=float),
        np.asarray(drug_erk, dtype=float),
        np.asarray(control_akt, dtype=float),
        np.asarray(control_erk, dtype=float),
        np.asarray(target_viability, dtype=float),
    ]
    shape = arrays[0].shape
    if not shape or any(array.shape != shape for array in arrays):
        raise ValueError("All signal and target arrays must be non-empty and aligned.")
    factors = (
        np.ones(shape, dtype=float)
        if akt_inhibition_factors is None
        else np.asarray(akt_inhibition_factors, dtype=float)
    )
    if factors.shape != shape:
        raise ValueError("AKT inhibition factors must align with the signal arrays.")
    if not all(np.all(np.isfinite(array)) for array in arrays) or not np.all(np.isfinite(factors)):
        return ViabilityCoefficients(1, 1.0, 1.0, float("inf"))

    target = arrays[-1]
    candidates: list[ViabilityCoefficients] = []
    for intercept in (1, -1):
        def objective(coefficients: np.ndarray) -> float:
            predicted = predict_linear_viability(
                arrays[0],
                arrays[1],
                arrays[2],
                arrays[3],
                factors,
                intercept=intercept,
                akt_coefficient=float(coefficients[0]),
                erk_coefficient=float(coefficients[1]),
            )
            return _finite_rmse(predicted, target)

        result = minimize(
            objective,
            x0=np.array([1.0, 1.0]),
            method="L-BFGS-B",
            bounds=((1e-10, None), (1e-10, None)),
        )
        coefficients = np.asarray(result.x, dtype=float)
        score = objective(coefficients)
        candidates.append(
            ViabilityCoefficients(
                intercept=intercept,
                akt=float(coefficients[0]),
                erk=float(coefficients[1]),
                rmse=score,
            )
        )
    return min(candidates, key=lambda item: item.rmse)


class EstimationError(RuntimeError):
    """Raised when a parameter-estimation run cannot produce a valid fit."""


# Simulation imports are delayed to keep worker-process serialization
# straightforward.


class ParameterEstimator:
    """Differential-evolution estimator for one model and random seed."""

    def __init__(self, model_name: str, config: dict[str, Any], training_data: Any):
        self.model_name = model_name
        self.config = config
        self.training_data = pd.DataFrame(training_data).copy()
        self._prepared = False

    def __getstate__(self) -> dict[str, Any]:
        """Exclude imported modules/solver objects when sent to worker processes."""

        state = self.__dict__.copy()
        state.pop("model", None)
        state.pop("engine", None)
        state["_prepared"] = False
        return state

    def prepare(self) -> None:
        """Load the model and create the shared simulation engine."""

        from .simulation import ModelAdapter, SimulationEngine

        self.model = ModelAdapter.load(self.model_name)
        self.engine = SimulationEngine.from_config(self.model, self.config, profile="viability")
        self.targets = self.training_data.loc[
            self.training_data["concentration"] > 0
        ].reset_index(drop=True)
        required = {
            "drug",
            "with_hrg",
            "with_fixed_lor",
            "variant",
            "concentration",
            "target_viability",
        }
        missing = required - set(self.targets.columns)
        if missing:
            raise EstimationError(f"Training data is missing columns: {sorted(missing)}")
        if self.targets.empty:
            raise EstimationError("Training data has no positive-concentration targets.")
        estimation = self.config["estimation"]
        self.inhibitor_names = tuple(
            str(name) for name in self.config["training_conditions"]["inhibitor_names"]
        )
        default_model_values = self.model.free_values(
            self.model.default_parameters(), self.model.default_initial_values()
        )
        inhibitor_default = float(estimation["initial_inhibition_constant"])
        if inhibitor_default <= 0 or np.any(default_model_values <= 0):
            raise EstimationError("All outer-estimation defaults must be positive.")
        defaults = np.concatenate(
            (default_model_values, np.full(len(self.inhibitor_names), inhibitor_default))
        )
        self.initial_log_values = np.log10(defaults)
        half_width = float(estimation["log10_half_width"])
        self.bounds = tuple(
            (float(value - half_width), float(value + half_width))
            for value in self.initial_log_values
        )
        self._prepared = True

    def run_seed(self, seed: int) -> Any:
        """Run one seed and return a :class:`~eml4alk.results.FitResult`."""

        if not self._prepared:
            self.prepare()
        return self._run_seed_impl(seed)

    def _run_seed_impl(self, seed: int) -> Any:
        from .results import FitResult

        settings = self.config["estimation"]
        generation = 0
        threshold = float(settings["rmse_threshold"])

        def callback(candidate: np.ndarray, convergence: float) -> bool:
            del convergence
            nonlocal generation
            generation += 1
            if generation % 10:
                return False
            return bool(
                settings.get("stop_when_threshold_reached", False)
                and self.objective(candidate) <= threshold
            )

        result = differential_evolution(
            self.objective,
            self.bounds,
            strategy=str(settings["strategy"]),
            maxiter=int(settings["max_iterations"]),
            popsize=int(settings["population_size"]),
            mutation=tuple(float(value) for value in settings["mutation"]),
            recombination=float(settings["recombination"]),
            # RandomState gives each integer seed a reproducible population
            # sequence through SciPy's rng interface.
            rng=np.random.RandomState(int(seed)),
            init=str(settings["initialization"]),
            updating=str(settings["updating"]),
            polish=bool(settings["polish"]),
            tol=float(settings["relative_tolerance"]),
            atol=float(settings["absolute_tolerance"]),
            workers=int(settings["workers"]),
            callback=callback,
            disp=True,
        )
        parameters, initials, inhibitors = self._unpack(result.x)
        coefficients = self.evaluate(parameters, initials, inhibitors)
        final_rmse = float(coefficients.rmse)
        if not np.isfinite(final_rmse):
            raise EstimationError(f"Seed {seed} produced a non-finite final objective.")
        if bool(settings.get("stop_when_threshold_reached", False)) and final_rmse <= threshold:
            termination_reason = "rmse_threshold_reached"
        elif int(result.nit) >= int(settings["max_iterations"]):
            termination_reason = "maximum_iterations_reached"
        elif bool(result.success):
            termination_reason = "population_converged"
        else:
            termination_reason = str(result.message).strip().lower().replace(" ", "_")
        optimizer_settings = {
            "method": "differential_evolution",
            "strategy": str(settings["strategy"]),
            "max_iterations": int(settings["max_iterations"]),
            "population_size": int(settings["population_size"]),
            "mutation": [float(value) for value in settings["mutation"]],
            "recombination": float(settings["recombination"]),
            "initialization": str(settings["initialization"]),
            "polish": bool(settings["polish"]),
            "updating": str(settings["updating"]),
            "relative_tolerance": float(settings["relative_tolerance"]),
            "absolute_tolerance": float(settings["absolute_tolerance"]),
            "workers": int(settings["workers"]),
            "log10_half_width": float(settings["log10_half_width"]),
            "stop_when_threshold_reached": bool(
                settings.get("stop_when_threshold_reached", False)
            ),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "solver_method": self.engine.settings.method,
            "solver_relative_tolerance": self.engine.settings.relative_tolerance,
            "solver_absolute_tolerance": self.engine.settings.absolute_tolerance,
            "signal_metric": str(self.config["simulation"]["signal_metric"]),
            "fixed_lorlatinib_concentration": self.engine.fixed_lor_concentration,
        }
        return FitResult(
            model=self.model_name,
            seed=int(seed),
            final_rmse=final_rmse,
            rmse_threshold=threshold,
            accepted=final_rmse <= threshold,
            termination_reason=termination_reason,
            parameters=parameters,
            parameter_names=self.model.parameter_names,
            initial_values=initials,
            species_names=self.model.species_names,
            estimated_parameter_names=self.model.estimated_parameter_names,
            estimated_initial_names=self.model.estimated_initial_names,
            viability_intercept=coefficients.intercept,
            akt_coefficient=coefficients.akt,
            erk_coefficient=coefficients.erk,
            inhibitor_names=self.inhibitor_names,
            inhibitor_values=np.asarray(
                [inhibitors[name] for name in self.inhibitor_names], dtype=float
            ),
            optimizer_settings=optimizer_settings,
            signal_metric="mean",
        )

    def _unpack(
        self, log_values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        if not self._prepared:
            self.prepare()
        values = np.asarray(log_values, dtype=float)
        if values.shape != (len(self.bounds),):
            raise EstimationError(f"Expected {len(self.bounds)} log values, got {values.shape}.")
        actual = np.power(10.0, values)
        model_count = len(actual) - len(self.inhibitor_names)
        parameters, initials = self.model.assemble_free_values(actual[:model_count])
        inhibitors = {
            name: float(value)
            for name, value in zip(self.inhibitor_names, actual[model_count:])
        }
        return parameters, initials, inhibitors

    def objective(self, log_values: np.ndarray) -> float:
        """Return nested-fit RMSE, with an explicit penalty on failed ODE solves."""

        if not self._prepared:
            self.prepare()
        try:
            parameters, initials, inhibitors = self._unpack(log_values)
            return float(self.evaluate(parameters, initials, inhibitors).rmse)
        except (ValueError, FloatingPointError, EstimationError):
            return 1e12
        except Exception as exc:
            from .simulation import SimulationError

            if isinstance(exc, SimulationError):
                return 1e12
            raise

    def evaluate(
        self,
        parameters: np.ndarray,
        initial_values: np.ndarray,
        inhibitor_constants: Mapping[str, float],
    ) -> ViabilityCoefficients:
        """Simulate all targets and solve the inner viability optimization."""

        if not self._prepared:
            self.prepare()
        from .simulation import Condition

        drug_akt: list[float] = []
        drug_erk: list[float] = []
        control_akt: list[float] = []
        control_erk: list[float] = []
        akt_factors: list[float] = []
        targets: list[float] = []
        control_cache: dict[tuple[str, bool, bool, str], Any] = {}

        for row in self.targets.itertuples(index=False):
            condition = Condition(
                drug=str(row.drug),
                with_hrg=bool(row.with_hrg),
                with_fixed_lor=bool(row.with_fixed_lor),
                variant=str(row.variant),
                concentration=float(row.concentration),
            )
            cache_key = (
                condition.drug,
                condition.with_hrg,
                condition.with_fixed_lor,
                condition.variant,
            )
            if cache_key not in control_cache:
                control_solution, _ = self.engine.solve_training_condition(
                    parameters,
                    initial_values,
                    inhibitor_constants,
                    condition.control(),
                )
                control_cache[cache_key] = self.engine.summarize_signals(control_solution)
            drug_solution, akt_factor = self.engine.solve_training_condition(
                parameters,
                initial_values,
                inhibitor_constants,
                condition,
            )
            drug_summary = self.engine.summarize_signals(drug_solution)
            control_summary = control_cache[cache_key]
            drug_akt.append(drug_summary.akt)
            drug_erk.append(drug_summary.erk)
            control_akt.append(control_summary.akt)
            control_erk.append(control_summary.erk)
            akt_factors.append(akt_factor)
            targets.append(float(row.target_viability))

        return fit_viability_coefficients(
            np.asarray(drug_akt),
            np.asarray(drug_erk),
            np.asarray(control_akt),
            np.asarray(control_erk),
            np.asarray(targets),
            np.asarray(akt_factors),
        )


def run_estimation(
    *,
    model_name: str,
    config: dict[str, Any],
    training_data: pd.DataFrame,
    output_directory: str | Path,
    seeds: tuple[int, ...],
) -> list[Any]:
    """Run and save requested seeds, safely resuming a partial model run."""

    from .results import completed_seeds, load_accepted_fits, record_fit

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    completed = completed_seeds(output)
    estimator = ParameterEstimator(model_name, config, training_data)
    for seed in seeds:
        if seed in completed:
            print(f"[{model_name}] seed {seed}: already recorded; skipping")
            continue
        print(f"[{model_name}] seed {seed}: starting differential evolution")
        result = estimator.run_seed(seed)
        fit_path, _ = record_fit(result, output)
        print(
            f"[{model_name}] seed {seed}: RMSE={result.final_rmse:.6f}, "
            f"accepted={result.accepted}, saved={fit_path.name}"
        )
    minimum = int(config["estimation"]["minimum_accepted_sets"])
    return load_accepted_fits(
        output,
        expected_model=model_name,
        expected_threshold=float(config["estimation"]["rmse_threshold"]),
        minimum_count=minimum,
    )

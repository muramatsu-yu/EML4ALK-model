"""Shared target effects and background scenarios for simulation analyses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TargetEffect:
    """Model parameters or terminal readouts scaled for one abstract target."""

    parameter_names: tuple[str, ...] = ()
    readout_names: tuple[str, ...] = ()


TARGET_EFFECTS: dict[str, TargetEffect] = {
    "pALK": TargetEffect(("k20_V1", "k20_V3", "k23_V1", "k23_V3")),
    "pErbB1": TargetEffect(("kf3", "kf6")),
    "pErbB2_3": TargetEffect(("kf12", "kf15")),
    "aPI3K": TargetEffect(("V42",)),
    "PIP3": TargetEffect(("V44",)),
    "pAKT": TargetEffect(readout_names=("pAKT",)),
    "pShc_GS": TargetEffect(("V32",)),
    "Ras_GTP": TargetEffect(("V35",)),
    "aRaf": TargetEffect(("V37",)),
    "pMEK": TargetEffect(("V39",)),
    "pERK": TargetEffect(readout_names=("pERK",)),
}


PATHWAY_TARGETS = {
    "RTK (ALK/ERBB)": ("pALK", "pErbB1", "pErbB2_3"),
    "PI3K/AKT": ("aPI3K", "PIP3", "pAKT"),
    "RAS/MAPK": ("pShc_GS", "Ras_GTP", "aRaf", "pMEK", "pERK"),
}


@dataclass(frozen=True)
class PredictionScenario:
    """Background stimulus and ALK inhibition applied before a target pair."""

    name: str
    with_hrg: bool
    alk_inhibition: float

    @property
    def alk_activity(self) -> float:
        return 1.0 - self.alk_inhibition


def scenarios_from_config(config: Mapping[str, Any]) -> tuple[PredictionScenario, ...]:
    """Build and validate configured prediction scenarios."""

    scenarios = []
    for item in config["drug_prediction"]["scenarios"]:
        inhibition = float(item["alk_inhibition"])
        if not 0 <= inhibition < 1:
            raise ValueError(f"ALK inhibition must lie in [0, 1): {inhibition}")
        scenarios.append(
            PredictionScenario(
                name=str(item["name"]),
                with_hrg=bool(item["with_hrg"]),
                alk_inhibition=inhibition,
            )
        )
    return tuple(scenarios)


def parameter_activity_map(
    model: Any,
    target_activities: Mapping[str, float],
) -> tuple[dict[int, float], dict[int, float]]:
    """Map target activities to model parameter/readout indices.

    Effects that share a model parameter are multiplied. Every configured
    name must exist in the selected model.
    """

    parameter_activities: dict[int, float] = {}
    readout_activities: dict[int, float] = {}
    for target, activity in target_activities.items():
        if target not in TARGET_EFFECTS:
            raise ValueError(f"Unknown inhibition target: {target}")
        if not 0 <= float(activity) <= 1:
            raise ValueError(f"Target activity must lie in [0, 1]: {target}={activity}")
        effect = TARGET_EFFECTS[target]
        for name in effect.parameter_names:
            try:
                index = model.parameter_names.index(name)
            except ValueError as exc:
                raise ValueError(f"Model {model.name!r} has no parameter {name!r}") from exc
            parameter_activities[index] = parameter_activities.get(index, 1.0) * float(activity)
        for name in effect.readout_names:
            try:
                index = model.species_names.index(name)
            except ValueError as exc:
                raise ValueError(f"Model {model.name!r} has no species {name!r}") from exc
            readout_activities[index] = readout_activities.get(index, 1.0) * float(activity)
    return parameter_activities, readout_activities

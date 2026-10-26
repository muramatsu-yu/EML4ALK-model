#!/usr/bin/env python3
"""Build a source-traceable dictionary of the fitted Hill model.

Step 1 of the additional analysis is intentionally descriptive.  This script
does not solve the ODEs, perturb parameters, or infer biological relationships.
It extracts model names, rate laws, parameter references, and stoichiometric
changes directly from the shared model source code and combines them with explicitly
labelled manuscript-observable definitions.
"""

from __future__ import annotations

import ast
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .paths import (  # noqa: E402
    MODEL_SOURCE,
    MODEL_DICTIONARY_OUTPUT,
    WORKSPACE,
    ensure_output_directories,
)


from .model_access import (
    MODEL_DIR,
    N_PARAMETERS,
    N_SPECIES,
    N_REACTIONS,
    N_CALIBRATION_VARIABLES,
    reference_fits,
)

PARAMETER_NAMES_SOURCE = MODEL_DIR / "name2idx" / "parameters.py"
SPECIES_NAMES_SOURCE = MODEL_DIR / "name2idx" / "species.py"
REACTION_SOURCE = MODEL_DIR / "reaction_network.py"
ODE_SOURCE = MODEL_DIR / "ode.py"
SEARCH_SOURCE = MODEL_DIR / "search_param.py"
ESTIMATOR_SOURCE = MODEL_DIR.parents[1] / "src" / "eml4alk" / "estimation.py"
ANALYZER_SOURCE = MODEL_SOURCE / "result_analyzer.py"
VIABILITY_SOURCE = MODEL_DIR.parents[1] / "src" / "eml4alk" / "simulation.py"
TARGET_SOURCE = MODEL_DIR.parents[1] / "src" / "eml4alk" / "perturbations.py"


# These labels organize code-defined reactions for reading and plotting. They
# do not add species or mechanisms beyond the equations in reaction_network.py.
PATHWAY_GROUPS = {
    range(1, 9): "GF1/ErbB1 upstream",
    range(10, 18): "GF2/ErbB2_3 upstream",
    range(19, 26): "EML4-ALK upstream",
    range(27, 31): "post-receptor Shc/PI3K reactions",
    range(32, 41): "Shc-Ras-Raf-MEK-ERK branch",
    range(42, 46): "PI3K-PIP3-AKT branch",
    range(47, 50): "receptor/ALK loss",
    range(52, 55): "zero-rate pShc dissociation bookkeeping",
    range(55, 56): "zero-rate HRG/V3_ErbB bookkeeping",
}

VARIANT_PARAMETERS = {
    "n_COND_V1": "V1-specific; V3 simulation sets it to zero",
    "K_COND_V1": "V1-specific; V3 simulation sets it to zero",
    "k20_V1": "V1-specific; V3 simulation sets it to zero",
    "k23_V1": "V1-specific; V3 simulation sets it to zero",
    "n_COND_V3": "V3-specific; V1 simulation sets it to zero",
    "K_COND_V3": "V3-specific; V1 simulation sets it to zero",
    "k20_V3": "V3-specific; V1 simulation sets it to zero",
    "k23_V3": "V3-specific; V1 simulation sets it to zero",
}


def relative_source(path: Path, line: int | None = None) -> str:
    """Return a workspace-relative source reference."""

    import os

    reference = os.path.relpath(path, WORKSPACE)
    return f"{reference}:{line}" if line is not None else reference


def parse_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def literal_assignment(path: Path, variable: str) -> Any:
    """Read a module-level literal assignment without importing the module."""

    for node in parse_tree(path).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if any(
                isinstance(target, ast.Name) and target.id == variable
                for target in targets
            ):
                return ast.literal_eval(value)
    raise ValueError(f"Could not find literal assignment {variable} in {path}.")


def find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one function named {name}, found {len(matches)}.")
    return matches[0]


def indexed_name(node: ast.AST, array_name: str, index_owner: str) -> str | None:
    """Return ``name`` from array[IndexOwner.name], if the AST matches."""

    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    if node.value.id != array_name:
        return None
    index = node.slice
    if (
        isinstance(index, ast.Attribute)
        and isinstance(index.value, ast.Name)
        and index.value.id == index_owner
    ):
        return index.attr
    return None


def evaluate_static_expression(
    node: ast.AST, values: dict[str, float], array_name: str
) -> float:
    """Evaluate the small numeric expression subset used for model defaults."""

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    referenced = indexed_name(node, array_name, "C" if array_name == "x" else "V")
    if referenced is not None:
        return values[referenced]
    if isinstance(node, ast.UnaryOp):
        operand = evaluate_static_expression(node.operand, values, array_name)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
    if isinstance(node, ast.BinOp):
        left = evaluate_static_expression(node.left, values, array_name)
        right = evaluate_static_expression(node.right, values, array_name)
        operations = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
            ast.Pow: lambda a, b: a**b,
        }
        for operation, function in operations.items():
            if isinstance(node.op, operation):
                return float(function(left, right))
    raise ValueError(f"Unsupported default expression: {ast.unparse(node)}")


def extract_defaults(
    path: Path,
    function_name: str,
    array_name: str,
    index_owner: str,
    all_names: list[str],
    base_value: float,
) -> dict[str, dict[str, Any]]:
    """Extract ordered indexed assignments and resolve shared defaults."""

    function = find_function(parse_tree(path), function_name)
    values = {name: float(base_value) for name in all_names}
    records = {
        name: {
            "value": float(base_value),
            "expression": str(base_value),
            "shared_from": "",
            "line": function.lineno,
        }
        for name in all_names
    }
    for node in function.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name = indexed_name(node.targets[0], array_name, index_owner)
        if name is None:
            continue
        value = evaluate_static_expression(node.value, values, array_name)
        shared_from = indexed_name(node.value, array_name, index_owner) or ""
        values[name] = value
        records[name] = {
            "value": value,
            "expression": ast.unparse(node.value),
            "shared_from": shared_from,
            "line": node.lineno,
        }
    return records


def extract_estimated_names(path: Path) -> tuple[list[str], list[str]]:
    """Extract the two independent fitted-index lists from SearchParam.__init__."""

    return (
        list(literal_assignment(path, "ESTIMATED_PARAMETER_NAMES")),
        list(literal_assignment(path, "ESTIMATED_INITIAL_NAMES")),
    )


def references(node: ast.AST, array_name: str, index_owner: str) -> list[str]:
    names = {
        name
        for child in ast.walk(node)
        if (name := indexed_name(child, array_name, index_owner)) is not None
    }
    return sorted(names)


def pathway_group(reaction_id: int) -> str:
    for ids, label in PATHWAY_GROUPS.items():
        if reaction_id in ids:
            return label
    raise ValueError(f"Reaction {reaction_id} has no organizational group.")


def extract_fluxes(path: Path) -> dict[int, dict[str, Any]]:
    function = find_function(parse_tree(path), "flux")
    fluxes: dict[int, dict[str, Any]] = {}
    for node in function.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "v"
            and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, int)
        ):
            continue
        reaction_id = int(target.slice.value)
        fluxes[reaction_id] = {
            "rate_law": ast.unparse(node.value),
            "parameters": references(node.value, "x", "C"),
            "species": references(node.value, "y", "V"),
            "signed_net_flux": isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Sub),
            "line": node.lineno,
        }
    return fluxes


def linear_flux_terms(node: ast.AST, sign: int = 1) -> list[tuple[int, int]]:
    """Flatten a dydt expression containing additions/subtractions of v[i]."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return linear_flux_terms(node.left, sign) + linear_flux_terms(node.right, sign)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return linear_flux_terms(node.left, sign) + linear_flux_terms(node.right, -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return linear_flux_terms(node.operand, -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return linear_flux_terms(node.operand, sign)
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "v"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        return [(int(node.slice.value), sign)]
    raise ValueError(f"Unsupported ODE flux expression: {ast.unparse(node)}")


def extract_stoichiometry(
    path: Path,
) -> tuple[dict[int, dict[str, int]], dict[int, int]]:
    function = find_function(parse_tree(path), "diffeq")
    stoichiometry: dict[int, dict[str, int]] = defaultdict(dict)
    lines: dict[int, int] = {}
    for node in function.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        species = indexed_name(node.targets[0], "dydt", "V")
        if species is None:
            continue
        for reaction_id, coefficient in linear_flux_terms(node.value):
            stoichiometry[reaction_id][species] = coefficient
            lines.setdefault(reaction_id, node.lineno)
    return dict(stoichiometry), lines


def format_term(name: str, coefficient: int) -> str:
    magnitude = abs(coefficient)
    return name if magnitude == 1 else f"{magnitude} {name}"


def nominal_equation(changes: dict[str, int], species_order: dict[str, int]) -> str:
    reactants = [
        format_term(name, coefficient)
        for name, coefficient in sorted(
            changes.items(), key=lambda item: species_order[item[0]]
        )
        if coefficient < 0
    ]
    products = [
        format_term(name, coefficient)
        for name, coefficient in sorted(
            changes.items(), key=lambda item: species_order[item[0]]
        )
        if coefficient > 0
    ]
    return f"{' + '.join(reactants) or '∅'} -> {' + '.join(products) or '∅'}"


def extract_virtual_targets(path: Path) -> dict[str, dict[str, list[str]]]:
    from eml4alk.perturbations import TARGET_EFFECTS

    return {
        name: {
            "params": list(effect.parameter_names),
            "readout_species": list(effect.readout_names),
        }
        for name, effect in TARGET_EFFECTS.items()
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def join_names(names: Iterable[str]) -> str:
    return ";".join(names)


def build_catalogs() -> dict[str, list[dict[str, Any]]]:
    parameter_names = list(literal_assignment(PARAMETER_NAMES_SOURCE, "NAMES"))
    species_names = list(literal_assignment(SPECIES_NAMES_SOURCE, "NAMES"))
    parameter_order = {name: index for index, name in enumerate(parameter_names)}
    species_order = {name: index for index, name in enumerate(species_names)}
    parameter_defaults = extract_defaults(
        ODE_SOURCE, "param_values", "x", "C", parameter_names, 1.0
    )
    species_defaults = extract_defaults(
        ODE_SOURCE, "initial_values", "y0", "V", species_names, 0.0
    )
    estimated_parameters, estimated_initials = extract_estimated_names(SEARCH_SOURCE)
    estimated_parameter_set = set(estimated_parameters)
    estimated_initial_set = set(estimated_initials)
    fluxes = extract_fluxes(REACTION_SOURCE)
    stoichiometry, stoichiometry_lines = extract_stoichiometry(ODE_SOURCE)

    if set(fluxes) != set(stoichiometry):
        raise RuntimeError(
            f"Flux/ODE reaction mismatch: flux-only={sorted(set(fluxes) - set(stoichiometry))}, "
            f"ODE-only={sorted(set(stoichiometry) - set(fluxes))}."
        )

    parameter_to_reactions: dict[str, list[int]] = defaultdict(list)
    species_to_rate_laws: dict[str, list[int]] = defaultdict(list)
    species_to_stoichiometry: dict[str, list[int]] = defaultdict(list)
    for reaction_id, record in fluxes.items():
        for parameter in record["parameters"]:
            parameter_to_reactions[parameter].append(reaction_id)
        for species in record["species"]:
            species_to_rate_laws[species].append(reaction_id)
        for species in stoichiometry[reaction_id]:
            species_to_stoichiometry[species].append(reaction_id)

    parameter_rows = []
    for index, name in enumerate(parameter_names):
        default = parameter_defaults[name]
        if name in estimated_parameter_set:
            status = "independently estimated"
        elif default["shared_from"]:
            status = "constrained copy"
        else:
            status = "fixed"
        parameter_rows.append(
            {
                "parameter_index": index,
                "parameter": name,
                "default_value": default["value"],
                "default_expression": default["expression"],
                "calibration_status": status,
                "shared_from": default["shared_from"],
                "variant_scope": VARIANT_PARAMETERS.get(
                    name, "shared between variant simulations"
                ),
                "reaction_ids": join_names(
                    map(str, sorted(parameter_to_reactions.get(name, [])))
                ),
                "units": "effective/model units; physical units not documented",
                "source": relative_source(ODE_SOURCE, default["line"]),
            }
        )

    species_rows = []
    for index, name in enumerate(species_names):
        default = species_defaults[name]
        species_rows.append(
            {
                "species_index": index,
                "species": name,
                "default_initial_value": default["value"],
                "default_expression": default["expression"],
                "initial_value_status": "independently estimated"
                if name in estimated_initial_set
                else "fixed at default",
                "variant_scope": "V3-specific effective initial component"
                if name == "V3_ErbB"
                else "present in shared state vector",
                "rate_law_reaction_ids": join_names(
                    map(str, sorted(species_to_rate_laws.get(name, [])))
                ),
                "stoichiometry_reaction_ids": join_names(
                    map(str, sorted(species_to_stoichiometry.get(name, [])))
                ),
                "units": "effective/model concentration units; physical units not documented",
                "source": relative_source(ODE_SOURCE, default["line"]),
            }
        )

    reaction_rows = []
    parameter_reaction_rows = []
    for reaction_id in sorted(fluxes):
        flux = fluxes[reaction_id]
        changes = stoichiometry[reaction_id]
        parameter_defaults_for_flux = [
            parameter_defaults[name]["value"] for name in flux["parameters"]
        ]
        all_parameters_zero = bool(parameter_defaults_for_flux) and all(
            np.isclose(value, 0.0) for value in parameter_defaults_for_flux
        )
        reaction_rows.append(
            {
                "reaction_id": reaction_id,
                "organizational_group": pathway_group(reaction_id),
                "nominal_ode_equation": nominal_equation(changes, species_order),
                "stoichiometric_changes": join_names(
                    f"{name}:{coefficient:+d}"
                    for name, coefficient in sorted(
                        changes.items(), key=lambda item: species_order[item[0]]
                    )
                ),
                "rate_law": flux["rate_law"],
                "parameter_names": join_names(
                    sorted(flux["parameters"], key=parameter_order.get)
                ),
                "state_names_in_rate_law": join_names(
                    sorted(flux["species"], key=species_order.get)
                ),
                "signed_net_flux": flux["signed_net_flux"],
                "all_referenced_parameters_zero_at_default": all_parameters_zero,
                "rate_law_source": relative_source(REACTION_SOURCE, flux["line"]),
                "stoichiometry_source": relative_source(
                    ODE_SOURCE, stoichiometry_lines[reaction_id]
                ),
            }
        )
        for parameter in sorted(flux["parameters"], key=parameter_order.get):
            parameter_reaction_rows.append(
                {
                    "parameter": parameter,
                    "reaction_id": reaction_id,
                    "organizational_group": pathway_group(reaction_id),
                    "calibration_status": next(
                        row["calibration_status"]
                        for row in parameter_rows
                        if row["parameter"] == parameter
                    ),
                    "rate_law": flux["rate_law"],
                    "source": relative_source(REACTION_SOURCE, flux["line"]),
                }
            )

    virtual_target_rows = []
    for target, effect in extract_virtual_targets(TARGET_SOURCE).items():
        parameters = effect.get("params", [])
        readouts = effect.get("readout_species", [])
        effect_type = (
            "kinetic-parameter activity scaling"
            if parameters
            else "terminal-readout scaling for viability only"
        )
        virtual_target_rows.append(
            {
                "virtual_target": target,
                "effect_type": effect_type,
                "parameter_names": join_names(parameters),
                "readout_species": join_names(readouts),
                "interpretation_limit": (
                    "Scales configured kinetic parameters before ODE solution."
                    if parameters
                    else "Does not perturb ODE dynamics; scales the terminal signal used by viability."
                ),
                "source": relative_source(TARGET_SOURCE),
            }
        )

    observable_rows = [
        {
            "observable": "pALK",
            "mathematical_definition": "pALK + pALK_PI3K + pALK_aPI3K + pALK_Shc + pALK_pShc",
            "temporal_use": "full trajectory; future summaries to be agreed",
            "role": "primary signalling output; manuscript legacy definition",
            "source": relative_source(ANALYZER_SOURCE),
        },
        {
            "observable": "raw pAKT",
            "mathematical_definition": "pAKT",
            "temporal_use": "full trajectory and arithmetic mean over 0–1800 s for viability",
            "role": "primary signalling output and viability input",
            "source": relative_source(VIABILITY_SOURCE),
        },
        {
            "observable": "raw pERK",
            "mathematical_definition": "pERK",
            "temporal_use": "full trajectory and arithmetic mean over 0–1800 s for viability",
            "role": "primary signalling output and viability input",
            "source": relative_source(VIABILITY_SOURCE),
        },
        {
            "observable": "raw PIP3",
            "mathematical_definition": "PIP3",
            "temporal_use": "full trajectory; future summaries to be agreed",
            "role": "mechanistic intermediate prioritized after PI discussion",
            "source": relative_source(SPECIES_NAMES_SOURCE),
        },
        {
            "observable": "cell viability (%)",
            "mathematical_definition": "100 * (1 + b*mean_t(pAKT_condition)/f_AKT + c*mean_t(pERK_condition)) / (1 + b*mean_t(pAKT_control) + c*mean_t(pERK_control))",
            "temporal_use": "mean_t is the arithmetic mean over 1,801 points from 0–1800 s; f_AKT=1 unless AKTVIII readout inhibition is applied",
            "role": "primary phenotypic output; unbounded legacy linear readout",
            "source": relative_source(VIABILITY_SOURCE),
        },
        {
            "observable": "V3-minus-V1 contrast",
            "mathematical_definition": "observable(V3, same condition and fit) - observable(V1, same condition and fit)",
            "temporal_use": "paired contrast at each time point or for an agreed summary",
            "role": "planned analysis definition; not an additional model state",
            "source": "workflow decision recorded in docs/VARIABILITY_SENSITIVITY_AND_NETWORK_VULNERABILITY.md",
        },
    ]

    inhibitor_keys = set(reference_fits()[0].inhibitor_names)
    calibration_rows = []
    calibration_rows.extend(
        {
            "variable": name,
            "variable_type": "ODE kinetic parameter",
            "optimization_level": "outer differential evolution",
            "storage_component": "reference NPZ: parameters",
            "source": relative_source(SEARCH_SOURCE),
        }
        for name in estimated_parameters
    )
    calibration_rows.extend(
        {
            "variable": name,
            "variable_type": "initial concentration",
            "optimization_level": "outer differential evolution",
            "storage_component": "reference NPZ: initial_values",
            "source": relative_source(SEARCH_SOURCE),
        }
        for name in estimated_initials
    )
    calibration_rows.extend(
        {
            "variable": f"inh_{name}",
            "variable_type": "drug-effect constant",
            "optimization_level": "outer differential evolution",
            "storage_component": "reference NPZ: inhibitor_values",
            "source": relative_source(ESTIMATOR_SOURCE),
        }
        for name in sorted(inhibitor_keys)
    )
    calibration_rows.extend(
        {
            "variable": name,
            "variable_type": "linear viability coefficient",
            "optimization_level": "nested optimization inside each objective evaluation",
            "storage_component": "reference NPZ: coefficients divided by viability_intercept",
            "source": relative_source(VIABILITY_SOURCE),
        }
        for name in ("b", "c")
    )

    expected = {
        "parameters": N_PARAMETERS,
        "species": N_SPECIES,
        "reactions": N_REACTIONS,
        "estimated_parameters": 57,
        "estimated_initials": 16,
        "inhibitor_constants": 5,
        "calibration_variables": N_CALIBRATION_VARIABLES,
    }
    observed = {
        "parameters": len(parameter_rows),
        "species": len(species_rows),
        "reactions": len(reaction_rows),
        "estimated_parameters": len(estimated_parameters),
        "estimated_initials": len(estimated_initials),
        "inhibitor_constants": len(inhibitor_keys),
        "calibration_variables": len(calibration_rows),
    }
    if observed != expected:
        raise RuntimeError(
            f"Model dictionary count regression failed: expected {expected}, observed {observed}."
        )

    zero_default_reactions = {
        row["reaction_id"]
        for row in reaction_rows
        if row["all_referenced_parameters_zero_at_default"]
    }
    if zero_default_reactions != {52, 53, 54, 55}:
        raise RuntimeError(
            f"Unexpected all-zero default reactions: {sorted(zero_default_reactions)}"
        )

    return {
        "parameters": parameter_rows,
        "species": species_rows,
        "reactions": reaction_rows,
        "parameter_reaction_map": parameter_reaction_rows,
        "virtual_targets": virtual_target_rows,
        "observables": observable_rows,
        "calibration_variables": calibration_rows,
    }


def main() -> int:
    ensure_output_directories()
    catalogs = build_catalogs()
    specifications = {
        "parameter_catalog.csv": (
            catalogs["parameters"],
            [
                "parameter_index",
                "parameter",
                "default_value",
                "default_expression",
                "calibration_status",
                "shared_from",
                "variant_scope",
                "reaction_ids",
                "units",
                "source",
            ],
        ),
        "species_catalog.csv": (
            catalogs["species"],
            [
                "species_index",
                "species",
                "default_initial_value",
                "default_expression",
                "initial_value_status",
                "variant_scope",
                "rate_law_reaction_ids",
                "stoichiometry_reaction_ids",
                "units",
                "source",
            ],
        ),
        "reaction_catalog.csv": (
            catalogs["reactions"],
            [
                "reaction_id",
                "organizational_group",
                "nominal_ode_equation",
                "stoichiometric_changes",
                "rate_law",
                "parameter_names",
                "state_names_in_rate_law",
                "signed_net_flux",
                "all_referenced_parameters_zero_at_default",
                "rate_law_source",
                "stoichiometry_source",
            ],
        ),
        "parameter_reaction_map.csv": (
            catalogs["parameter_reaction_map"],
            [
                "parameter",
                "reaction_id",
                "organizational_group",
                "calibration_status",
                "rate_law",
                "source",
            ],
        ),
        "virtual_target_catalog.csv": (
            catalogs["virtual_targets"],
            [
                "virtual_target",
                "effect_type",
                "parameter_names",
                "readout_species",
                "interpretation_limit",
                "source",
            ],
        ),
        "observable_catalog.csv": (
            catalogs["observables"],
            ["observable", "mathematical_definition", "temporal_use", "role", "source"],
        ),
        "calibration_variable_catalog.csv": (
            catalogs["calibration_variables"],
            [
                "variable",
                "variable_type",
                "optimization_level",
                "storage_component",
                "source",
            ],
        ),
    }
    for filename, (rows, fields) in specifications.items():
        write_csv(MODEL_DICTIONARY_OUTPUT / filename, rows, fields)

    print("Step 1 model dictionary generated without solving the ODE model.")
    print(f"Output directory: {MODEL_DICTIONARY_OUTPUT}")
    print(
        f"Catalogs: {N_PARAMETERS} parameters, {N_SPECIES} species, {N_REACTIONS} reactions, {N_CALIBRATION_VARIABLES} fitted variables."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

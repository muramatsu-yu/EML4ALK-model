#!/usr/bin/env python3
"""Step 3B: build source-derived reaction-activity Sankey-style diagrams.

This is a post-processing step. It reads the validated Step 1 reaction
catalogue and Step 3 robust flux candidates; it does not solve the ODE model.
Link width is median integrated absolute net activity. Direction is the
fit-level majority sign of signed integrated net flux. The diagrams are not
mass-conserved flows, control coefficients, or variance decompositions. The
existing pAKT/pERK-to-viability calculation is displayed as a separate
downstream model readout and never as a flux-width link.
"""

from __future__ import annotations

from .figures import save_figure, figure_path
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ..publication_style import configure_publication_style as configure_arial

configure_arial()

from .build_focused_sankey_publication import (
    FOCUSED as FOCUSED_REACTIONS,
    render_figure,
)
from .model_access import N_SPECIES, N_REACTIONS, EXPECTED_FITS
from .paths import (  # noqa: E402
    BASELINE_ENSEMBLE_OUTPUT,
    MODEL_DICTIONARY_OUTPUT,
    REACTION_FLUX_OUTPUT,
    REACTION_SANKEY_OUTPUT,
    ensure_output_directories,
)


VARIANTS = ("V1", "V3")
CONDITIONS = ("untreated", "alk_inhibition_80")
CONDITION_LABELS = {
    "untreated": "Untreated",
    "alk_inhibition_80": "ALK inhibition 80%",
}
INACTIVE_REACTIONS = (52, 53, 54, 55)
WIDTH_COLUMN = "candidate_width_median_integrated_absolute_net_activity"
Q25_COLUMN = "candidate_width_q25_integrated_absolute_net_activity"
Q75_COLUMN = "candidate_width_q75_integrated_absolute_net_activity"
DISPLAY_WIDTH_FLOOR_POINTS = 0.5
MAX_STATIC_WIDTH_POINTS = 11.0
MAX_HTML_WIDTH_PIXELS = 18.0

GROUP_COLORS = {
    "GF1/ErbB1 upstream": "#b07cc6",
    "GF2/ErbB2_3 upstream": "#7b6fd0",
    "EML4-ALK upstream": "#377eb8",
    "post-receptor Shc/PI3K reactions": "#6b6b6b",
    "Shc-Ras-Raf-MEK-ERK branch": "#e68613",
    "PI3K-PIP3-AKT branch": "#2a9d55",
    "receptor/ALK loss": "#9a9a9a",
    "zero-rate pShc dissociation bookkeeping": "#d0d0d0",
    "zero-rate HRG/V3_ErbB bookkeeping": "#d0d0d0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output override for software testing.",
    )
    return parser.parse_args()


def parse_semicolon_list(value: object) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def parse_stoichiometry(value: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in parse_semicolon_list(value):
        species, coefficient = item.rsplit(":", 1)
        result[species] = float(coefficient)
    return result


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    catalog_path = MODEL_DICTIONARY_OUTPUT / "reaction_catalog.csv"
    species_path = MODEL_DICTIONARY_OUTPUT / "species_catalog.csv"
    candidates_path = REACTION_FLUX_OUTPUT / "sankey_flux_width_candidates.csv"
    viability_path = BASELINE_ENSEMBLE_OUTPUT / "viability_by_fit.csv"
    for path in (catalog_path, species_path, candidates_path, viability_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    catalog = pd.read_csv(catalog_path).sort_values("reaction_id", kind="stable")
    species = pd.read_csv(species_path).sort_values("species_index", kind="stable")
    candidates = pd.read_csv(candidates_path)
    viability = pd.read_csv(viability_path)
    required = {
        "variant",
        "condition",
        "reaction_id",
        WIDTH_COLUMN,
        Q25_COLUMN,
        Q75_COLUMN,
        "majority_integrated_net_direction",
        "fraction_fits_supporting_majority_direction",
        "n_fits_supporting_majority_direction",
        "fraction_fits_sign_reversing",
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(
            "Step 3 Sankey candidates are not the robust-summary version; "
            f"missing columns: {sorted(missing)}. Run Step 3 with "
            "--reuse-fit-level first."
        )
    if len(catalog) != N_REACTIONS or catalog["reaction_id"].duplicated().any():
        raise ValueError("Expected 45 uniquely indexed source reactions.")
    if len(species) != N_SPECIES or species["species"].duplicated().any():
        raise ValueError("Expected 42 uniquely indexed source species.")
    return catalog, species, candidates, viability


def build_viability_summary(viability: pd.DataFrame) -> pd.DataFrame:
    """Recalculate and robustly summarize the existing linear viability readout."""

    required = {
        "fit_id",
        "variant",
        "condition",
        "normalization",
        "mean_pAKT",
        "mean_pERK",
        "reference_mean_pAKT",
        "reference_mean_pERK",
        "b_pAKT",
        "c_pERK",
        "linear_score_numerator",
        "linear_score_denominator",
        "viability_percent",
    }
    missing = required.difference(viability.columns)
    if missing:
        raise ValueError(
            f"Step 2 viability table is missing columns: {sorted(missing)}"
        )
    selected = viability[
        (viability["normalization"] == "untreated")
        & viability["variant"].isin(VARIANTS)
        & viability["condition"].isin(CONDITIONS)
    ].copy()
    expected_rows = len(VARIANTS) * len(CONDITIONS) * EXPECTED_FITS
    if len(selected) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} fit-level viability rows, found {len(selected)}."
        )
    if selected.duplicated(["fit_id", "variant", "condition"]).any():
        raise ValueError("Duplicate fit/variant/condition viability rows.")

    numerator = (
        1.0
        + selected["b_pAKT"] * selected["mean_pAKT"]
        + selected["c_pERK"] * selected["mean_pERK"]
    )
    denominator = (
        1.0
        + selected["b_pAKT"] * selected["reference_mean_pAKT"]
        + selected["c_pERK"] * selected["reference_mean_pERK"]
    )
    recalculated = 100.0 * numerator / denominator
    if not np.allclose(
        numerator, selected["linear_score_numerator"], atol=1e-12, rtol=1e-12
    ):
        raise ValueError("Recalculated viability numerators do not match Step 2.")
    if not np.allclose(
        denominator, selected["linear_score_denominator"], atol=1e-12, rtol=1e-12
    ):
        raise ValueError("Recalculated viability denominators do not match Step 2.")
    if not np.allclose(
        recalculated, selected["viability_percent"], atol=1e-10, rtol=1e-10
    ):
        raise ValueError("Recalculated viability does not match Step 2.")
    selected["recalculated_viability_percent"] = recalculated

    rows: list[dict[str, object]] = []
    for (variant, condition), group in selected.groupby(
        ["variant", "condition"], sort=False
    ):
        values = group["recalculated_viability_percent"].to_numpy(float)
        rows.append(
            {
                "variant": variant,
                "condition": condition,
                "normalization": "untreated",
                "reference_condition": "untreated",
                "n_fits": len(values),
                "mean_viability_percent": float(values.mean()),
                "std_viability_percent_ddof0": float(values.std(ddof=0)),
                "median_viability_percent": float(np.median(values)),
                "q25_viability_percent": float(np.quantile(values, 0.25)),
                "q75_viability_percent": float(np.quantile(values, 0.75)),
                "minimum_viability_percent": float(values.min()),
                "maximum_viability_percent": float(values.max()),
                "n_negative_viability": int(np.count_nonzero(values < 0)),
                "fraction_negative_viability": float(np.mean(values < 0)),
                "readout_bounded": False,
            }
        )
    summary = pd.DataFrame(rows)
    if len(summary) != len(VARIANTS) * len(CONDITIONS):
        raise ValueError("Incomplete viability context summary.")
    return summary.sort_values(["condition", "variant"], kind="stable").reset_index(
        drop=True
    )


def validate_and_select(candidates: pd.DataFrame) -> pd.DataFrame:
    selected = candidates[
        candidates["variant"].isin(VARIANTS) & candidates["condition"].isin(CONDITIONS)
    ].copy()
    expected = len(VARIANTS) * len(CONDITIONS) * N_REACTIONS
    if len(selected) != expected:
        raise ValueError(
            f"Expected {expected} selected context rows, found {len(selected)}."
        )
    if selected.duplicated(["variant", "condition", "reaction_id"]).any():
        raise ValueError("Duplicate reaction/context rows in Sankey candidates.")
    if (selected[WIDTH_COLUMN] < 0).any():
        raise ValueError("Sankey width cannot be negative.")
    if not (selected[Q25_COLUMN] <= selected[WIDTH_COLUMN]).all():
        raise ValueError("Q25 exceeds median activity in at least one row.")
    if not (selected[WIDTH_COLUMN] <= selected[Q75_COLUMN]).all():
        raise ValueError("Median activity exceeds Q75 in at least one row.")
    if not selected["fraction_fits_supporting_majority_direction"].between(0, 1).all():
        raise ValueError("Invalid direction-support fraction.")

    inactive = selected[selected["reaction_id"].isin(INACTIVE_REACTIONS)]
    if not np.allclose(inactive[WIDTH_COLUMN], 0.0, atol=0.0, rtol=0.0):
        raise ValueError("Reactions 52–55 unexpectedly have nonzero median activity.")
    active = selected[~selected["reaction_id"].isin(INACTIVE_REACTIONS)]
    if (active[WIDTH_COLUMN] <= 0).any():
        raise ValueError("An expected active reaction has zero median activity.")
    return selected.sort_values(
        ["condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def build_full_link_table(
    selected: pd.DataFrame, catalog: pd.DataFrame
) -> pd.DataFrame:
    metadata_columns = [
        "reaction_id",
        "state_names_in_rate_law",
        "all_referenced_parameters_zero_at_default",
    ]
    joined = selected.merge(
        catalog[metadata_columns], on="reaction_id", how="left", validate="many_to_one"
    )
    rows: list[dict[str, object]] = []
    for row in joined.itertuples(index=False):
        stoichiometry = parse_stoichiometry(row.stoichiometric_changes)
        referenced_states = parse_semicolon_list(row.state_names_in_rate_law)
        direction = row.majority_integrated_net_direction
        if direction == "positive":
            sources = [name for name, value in stoichiometry.items() if value < 0]
            targets = [name for name, value in stoichiometry.items() if value > 0]
        elif direction == "negative":
            sources = [name for name, value in stoichiometry.items() if value > 0]
            targets = [name for name, value in stoichiometry.items() if value < 0]
        elif direction == "zero":
            sources = [name for name, value in stoichiometry.items() if value < 0]
            targets = [name for name, value in stoichiometry.items() if value > 0]
        else:
            sources = []
            targets = []
        modifiers = [name for name in referenced_states if name not in stoichiometry]

        common = {
            "variant": row.variant,
            "condition": row.condition,
            "reaction_id": int(row.reaction_id),
            "reaction_node": f"R{int(row.reaction_id)}",
            "organizational_group": row.organizational_group,
            "nominal_ode_equation": row.nominal_ode_equation,
            "rate_law": row.rate_law,
            "median_integrated_absolute_net_activity": float(
                getattr(row, WIDTH_COLUMN)
            ),
            "q25_integrated_absolute_net_activity": float(getattr(row, Q25_COLUMN)),
            "q75_integrated_absolute_net_activity": float(getattr(row, Q75_COLUMN)),
            "majority_integrated_net_direction": direction,
            "n_fits_supporting_majority_direction": int(
                row.n_fits_supporting_majority_direction
            ),
            "fraction_fits_supporting_majority_direction": float(
                row.fraction_fits_supporting_majority_direction
            ),
            "fraction_fits_sign_reversing": float(row.fraction_fits_sign_reversing),
            "inactive_bookkeeping_reaction": int(row.reaction_id) in INACTIVE_REACTIONS,
        }
        for species in sources:
            rows.append(
                {
                    **common,
                    "link_role": "stoichiometric_input",
                    "species": species,
                    "source": species,
                    "target": common["reaction_node"],
                    "stoichiometric_coefficient_magnitude": abs(stoichiometry[species]),
                    "width_encodes_activity": True,
                }
            )
        for species in targets:
            rows.append(
                {
                    **common,
                    "link_role": "stoichiometric_output",
                    "species": species,
                    "source": common["reaction_node"],
                    "target": species,
                    "stoichiometric_coefficient_magnitude": abs(stoichiometry[species]),
                    "width_encodes_activity": True,
                }
            )
        for species in modifiers:
            rows.append(
                {
                    **common,
                    "link_role": "rate_law_modifier",
                    "species": species,
                    "source": species,
                    "target": common["reaction_node"],
                    "stoichiometric_coefficient_magnitude": 0.0,
                    "width_encodes_activity": False,
                }
            )
    return pd.DataFrame(rows)


def focused_reaction_table(selected: pd.DataFrame) -> pd.DataFrame:
    table = selected[selected["reaction_id"].isin(FOCUSED_REACTIONS)].copy()
    table["within_trajectory_reversal_flag"] = table["fraction_fits_sign_reversing"] > 0
    return table.sort_values(
        ["condition", "variant", "reaction_id"], kind="stable"
    ).reset_index(drop=True)


def plot_focused_comparison(
    focused: pd.DataFrame,
    viability_summary: pd.DataFrame,
    condition: str,
    output_dir: Path,
) -> None:
    """Use the publication layout, with the existing viability readout separate."""
    global_max = float(focused[WIDTH_COLUMN].max())
    for variant in VARIANTS:
        context = focused[focused.condition.eq(condition) & focused.variant.eq(variant)]
        if set(context.reaction_id) != set(FOCUSED_REACTIONS) or len(context) != len(
            FOCUSED_REACTIONS
        ):
            raise ValueError(f"Incomplete focused context: {variant}, {condition}")
        if not context.majority_integrated_net_direction.eq("positive").all():
            raise ValueError("Direction requires a different rendering")
    fig, axes = render_figure(focused, condition, global_max)
    for ax, variant in zip(axes, VARIANTS):
        rows = viability_summary[
            viability_summary.condition.eq(condition)
            & viability_summary.variant.eq(variant)
        ]
        if len(rows) != 1:
            raise ValueError(f"Incomplete viability context: {variant}, {condition}")
        v = rows.iloc[0]
        ax.text(
            8.1,
            4.7,
            "Linear viability readout from mean pAKT/pERK\n"
            f"Median {v.median_viability_percent:.1f}% [IQR {v.q25_viability_percent:.1f}, {v.q75_viability_percent:.1f}]\n"
            f"Mean {v.mean_viability_percent:.1f} ± {v.std_viability_percent_ddof0:.1f}% (SD)\n"
            f"Negative: {int(v.n_negative_viability)}/{int(v.n_fits)} fits\n"
            "Untreated-normalized; unbounded; not flux",
            ha="center",
            va="center",
            fontsize=8,
            linespacing=1.4,
            color="#637581",
            bbox=dict(facecolor="#FAFAFA", edgecolor="#D3D8DC", pad=5),
        )
    stem = f"focused_reaction_activity_sankey_{condition}"
    save_figure(fig, output_dir / f"{stem}.png")
    plt.close(fig)


def build_species_orders(
    catalog: pd.DataFrame, active_ids: list[int]
) -> tuple[list[str], list[str]]:
    reaction_rank = {reaction_id: rank for rank, reaction_id in enumerate(active_ids)}
    source_scores: dict[str, list[int]] = {}
    target_scores: dict[str, list[int]] = {}
    for row in catalog[catalog["reaction_id"].isin(active_ids)].itertuples(index=False):
        stoichiometry = parse_stoichiometry(row.stoichiometric_changes)
        modifiers = [
            name
            for name in parse_semicolon_list(row.state_names_in_rate_law)
            if name not in stoichiometry
        ]
        rank = reaction_rank[int(row.reaction_id)]
        for species, coefficient in stoichiometry.items():
            destination = source_scores if coefficient < 0 else target_scores
            destination.setdefault(species, []).append(rank)
        for species in modifiers:
            source_scores.setdefault(species, []).append(rank)
    source_order = sorted(source_scores, key=lambda x: (np.mean(source_scores[x]), x))
    target_order = sorted(target_scores, key=lambda x: (np.mean(target_scores[x]), x))
    return source_order, target_order


def html_document(
    selected: pd.DataFrame,
    catalog: pd.DataFrame,
    viability_summary: pd.DataFrame,
) -> str:
    catalog_indexed = catalog.set_index("reaction_id")
    active_ids = [
        int(value)
        for value in catalog[~catalog["reaction_id"].isin(INACTIVE_REACTIONS)][
            "reaction_id"
        ]
    ]
    group_order = list(
        dict.fromkeys(catalog_indexed.loc[active_ids, "organizational_group"].tolist())
    )
    ordered_ids = sorted(
        active_ids,
        key=lambda rid: (
            group_order.index(catalog_indexed.loc[rid, "organizational_group"]),
            rid,
        ),
    )
    source_order, target_order = build_species_orders(catalog, ordered_ids)
    contexts: dict[str, list[dict[str, object]]] = {}
    for condition in CONDITIONS:
        for variant in VARIANTS:
            key = f"{variant}|{condition}"
            subset = selected[
                (selected["variant"] == variant)
                & (selected["condition"] == condition)
                & (~selected["reaction_id"].isin(INACTIVE_REACTIONS))
            ].set_index("reaction_id")
            reaction_rows: list[dict[str, object]] = []
            for reaction_id in ordered_ids:
                row = subset.loc[reaction_id]
                metadata = catalog_indexed.loc[reaction_id]
                stoichiometry = parse_stoichiometry(metadata["stoichiometric_changes"])
                if row["majority_integrated_net_direction"] == "negative":
                    sources = [
                        name for name, value in stoichiometry.items() if value > 0
                    ]
                    targets = [
                        name for name, value in stoichiometry.items() if value < 0
                    ]
                else:
                    sources = [
                        name for name, value in stoichiometry.items() if value < 0
                    ]
                    targets = [
                        name for name, value in stoichiometry.items() if value > 0
                    ]
                modifiers = [
                    name
                    for name in parse_semicolon_list(
                        metadata["state_names_in_rate_law"]
                    )
                    if name not in stoichiometry
                ]
                reaction_rows.append(
                    {
                        "id": reaction_id,
                        "group": metadata["organizational_group"],
                        "equation": metadata["nominal_ode_equation"],
                        "rateLaw": metadata["rate_law"],
                        "sources": sources,
                        "targets": targets,
                        "modifiers": modifiers,
                        "median": float(row[WIDTH_COLUMN]),
                        "q25": float(row[Q25_COLUMN]),
                        "q75": float(row[Q75_COLUMN]),
                        "direction": row["majority_integrated_net_direction"],
                        "supportN": int(row["n_fits_supporting_majority_direction"]),
                        "supportFraction": float(
                            row["fraction_fits_supporting_majority_direction"]
                        ),
                        "reversalFraction": float(row["fraction_fits_sign_reversing"]),
                    }
                )
            contexts[key] = reaction_rows

    viability_contexts: dict[str, dict[str, object]] = {}
    for row in viability_summary.itertuples(index=False):
        key = f"{row.variant}|{row.condition}"
        viability_contexts[key] = {
            "median": float(row.median_viability_percent),
            "q25": float(row.q25_viability_percent),
            "q75": float(row.q75_viability_percent),
            "mean": float(row.mean_viability_percent),
            "std": float(row.std_viability_percent_ddof0),
            "minimum": float(row.minimum_viability_percent),
            "maximum": float(row.maximum_viability_percent),
            "nNegative": int(row.n_negative_viability),
            "nFits": int(row.n_fits),
            "normalization": row.normalization,
        }

    payload = {
        "contexts": contexts,
        "viability": viability_contexts,
        "orderedReactionIds": ordered_ids,
        "sourceOrder": source_order,
        "targetOrder": target_order,
        "colors": GROUP_COLORS,
        "maxMedian": float(
            selected[~selected["reaction_id"].isin(INACTIVE_REACTIONS)][
                WIDTH_COLUMN
            ].max()
        ),
        "maxLinkPixels": MAX_HTML_WIDTH_PIXELS,
        "displayFloorPixels": 0.6,
    }
    encoded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EML4-ALK full reaction-activity Sankey</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 18px; color: #222; }}
h1 {{ margin-bottom: 4px; }}
.note {{ max-width: 1200px; line-height: 1.4; color: #444; }}
#summary-row {{ display: flex; align-items: stretch; gap: 18px; margin: 14px 0; flex-wrap: wrap; }}
#controls {{ padding-top: 8px; }}
select {{ font-size: 15px; padding: 4px 8px; }}
#viability-card {{ min-width: 410px; padding: 10px 14px; border: 1px dashed #8a6d1f; border-radius: 7px; background: #fff4cc; line-height: 1.35; }}
#viability-card .warning {{ color: #6d5010; font-size: 13px; }}
#chart-wrap {{ border: 1px solid #bbb; overflow: auto; background: white; }}
svg {{ min-width: 1500px; }}
.flux-link {{ fill: none; opacity: 0.32; stroke-linecap: round; }}
.flux-link:hover {{ opacity: 0.88; }}
.modifier-link {{ fill: none; stroke: #777; stroke-width: 1; stroke-dasharray: 4 3; opacity: 0.32; }}
.modifier-link:hover {{ opacity: 0.9; stroke-width: 2; }}
.node {{ fill: #fafafa; stroke: #555; stroke-width: 0.7; }}
.reaction-node {{ stroke: #333; stroke-width: 0.6; }}
.label {{ font-size: 11px; dominant-baseline: middle; }}
.reaction-label {{ font-size: 10px; dominant-baseline: middle; }}
.legend-item {{ display: inline-flex; align-items: center; margin: 3px 12px 3px 0; }}
.swatch {{ width: 22px; height: 7px; display: inline-block; margin-right: 5px; }}
</style>
</head>
<body>
<h1>Full source-derived reaction-activity Sankey</h1>
<p class="note">
This reaction-centric bipartite view duplicates species into input/modifier and output columns so cyclic and reversible model structure can be displayed without inventing a conserved flow. Coloured link width is median integrated absolute net activity on one common linear scale across all four contexts. Dashed grey links are rate-law modifiers and do not encode activity. The separate viability card recalculates the existing pAKT/pERK-based linear readout for the selected context. Hover over a link or reaction for its exact values. Reactions 52–55 are omitted because their median activity is exactly zero.
</p>
<div id="summary-row"><div id="controls"><label for="context"><strong>Context:</strong></label>
<select id="context">
<option value="V1|untreated">V1 — Untreated</option>
<option value="V3|untreated">V3 — Untreated</option>
<option value="V1|alk_inhibition_80">V1 — ALK inhibition 80%</option>
<option value="V3|alk_inhibition_80">V3 — ALK inhibition 80%</option>
</select>
<label for="reaction-order"><strong>Reaction order:</strong></label>
<select id="reaction-order">
<option value="activity">Highest activity first</option>
<option value="pathway">Pathway grouping</option>
</select></div><div id="viability-card" aria-live="polite"></div></div>
<p class="note" id="order-description">Reactions are ordered from highest to lowest median activity in the selected context. Activity values and link widths are unchanged.</p>
<div id="legend"></div>
<div id="chart-wrap"><svg id="chart" width="1600"></svg></div>
<p class="note">A 0.6-pixel display floor keeps small active links visible; no logarithmic or per-panel normalization is used. Repeated widths on multiple stoichiometric inputs or outputs do not imply mass conservation. A reaction can carry high activity while exerting little output control.</p>
<script>
const DATA = {encoded};
const NS = 'http://www.w3.org/2000/svg';
const svg = document.getElementById('chart');
const select = document.getElementById('context');
const orderSelect = document.getElementById('reaction-order');
const viabilityCard = document.getElementById('viability-card');
function element(name, attrs, text) {{
  const e = document.createElementNS(NS, name);
  for (const [k,v] of Object.entries(attrs || {{}})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}}
function tooltip(r, role, species) {{
  return `R${{r.id}} — ${{r.equation}}\nGroup: ${{r.group}}\nRole: ${{role}}${{species ? ' ('+species+')' : ''}}\nMedian A: ${{r.median.toPrecision(5)}}\nIQR: [${{r.q25.toPrecision(5)}}, ${{r.q75.toPrecision(5)}}]\nIntegrated direction: ${{r.direction}} (${{r.supportN}}/42 fits)\nFits with within-trajectory reversal: ${{(100*r.reversalFraction).toFixed(1)}}%\nRate law: ${{r.rateLaw}}`;
}}
function path(x1,y1,x2,y2) {{
  const dx = (x2-x1)*0.48;
  return `M ${{x1}} ${{y1}} C ${{x1+dx}} ${{y1}}, ${{x2-dx}} ${{y2}}, ${{x2}} ${{y2}}`;
}}
function renderViability() {{
  const v = DATA.viability[select.value];
  viabilityCard.innerHTML = '';
  const title = document.createElement('strong');
  title.textContent = 'Existing linear cell-viability readout';
  viabilityCard.appendChild(title);
  const values = document.createElement('div');
  values.textContent = `Median ${{v.median.toFixed(1)}}% (IQR ${{v.q25.toFixed(1)}} to ${{v.q75.toFixed(1)}}%); mean ${{v.mean.toFixed(1)}} ± ${{v.std.toFixed(1)}}% (n=${{v.nFits}}; negative ${{v.nNegative}}/${{v.nFits}}).`;
  viabilityCard.appendChild(values);
  const warning = document.createElement('div');
  warning.className = 'warning';
  warning.textContent = 'Untreated-normalized, unbounded model score from time-mean pAKT and pERK. It is not a flux, probability, or variance contribution.';
  viabilityCard.appendChild(warning);
}}
function render() {{
  svg.innerHTML = '';
  renderViability();
  const reactions = [...DATA.contexts[select.value]];
  if (orderSelect.value === 'activity') reactions.sort((a,b)=>b.median-a.median || a.id-b.id);
  document.getElementById('order-description').textContent = orderSelect.value === 'activity'
    ? 'Reactions are ordered from highest to lowest median activity in the selected context. Activity values and link widths are unchanged.'
    : 'Reactions are grouped by pathway in their original order. Activity values and link widths are unchanged.';
  const row = 27, top = 42;
  const height = Math.max(1220, top*2 + row*reactions.length);
  svg.setAttribute('height', height);
  const sourceY = Object.fromEntries(DATA.sourceOrder.map((s,i)=>[s, top+i*(height-2*top)/Math.max(1,DATA.sourceOrder.length-1)]));
  const targetY = Object.fromEntries(DATA.targetOrder.map((s,i)=>[s, top+i*(height-2*top)/Math.max(1,DATA.targetOrder.length-1)]));
  const reactionY = Object.fromEntries(reactions.map((r,i)=>[r.id, top+i*row]));
  const xSource=210, xReaction=800, xTarget=1390;
  for (const r of reactions) {{
    const color = DATA.colors[r.group] || '#777';
    const w = Math.max(DATA.displayFloorPixels, DATA.maxLinkPixels*r.median/DATA.maxMedian);
    for (const s of r.sources) {{
      const p=element('path',{{d:path(xSource+8,sourceY[s],xReaction-8,reactionY[r.id]),class:'flux-link',stroke:color,'stroke-width':w}});
      p.appendChild(element('title',{{}},tooltip(r,'stoichiometric input',s))); svg.appendChild(p);
    }}
    for (const s of r.modifiers) {{
      const p=element('path',{{d:path(xSource+8,sourceY[s],xReaction-8,reactionY[r.id]),class:'modifier-link'}});
      p.appendChild(element('title',{{}},tooltip(r,'rate-law modifier',s))); svg.appendChild(p);
    }}
    for (const t of r.targets) {{
      const p=element('path',{{d:path(xReaction+8,reactionY[r.id],xTarget-8,targetY[t]),class:'flux-link',stroke:color,'stroke-width':w}});
      p.appendChild(element('title',{{}},tooltip(r,'stoichiometric output',t))); svg.appendChild(p);
    }}
  }}
  for (const s of DATA.sourceOrder) {{
    svg.appendChild(element('rect',{{x:xSource-7,y:sourceY[s]-7,width:14,height:14,rx:2,class:'node'}}));
    svg.appendChild(element('text',{{x:xSource-12,y:sourceY[s],class:'label','text-anchor':'end'}},s));
  }}
  for (const t of DATA.targetOrder) {{
    svg.appendChild(element('rect',{{x:xTarget-7,y:targetY[t]-7,width:14,height:14,rx:2,class:'node'}}));
    svg.appendChild(element('text',{{x:xTarget+12,y:targetY[t],class:'label'}},t));
  }}
  for (const r of reactions) {{
    const color=DATA.colors[r.group] || '#777';
    const rect=element('rect',{{x:xReaction-8,y:reactionY[r.id]-7,width:16,height:14,rx:2,class:'reaction-node',fill:color,'data-reaction-id':r.id,'data-median-activity':r.median}});
    rect.appendChild(element('title',{{}},tooltip(r,'reaction',''))); svg.appendChild(rect);
    const star=r.reversalFraction>0 ? '*' : '';
    svg.appendChild(element('text',{{x:xReaction+13,y:reactionY[r.id],class:'reaction-label'}},`R${{r.id}}${{star}} [A=${{r.median.toPrecision(3)}}] ${{r.equation}}`));
  }}
}}
const legend=document.getElementById('legend');
for (const [name,color] of Object.entries(DATA.colors)) {{
  if (name.startsWith('zero-rate')) continue;
  const item=document.createElement('span'); item.className='legend-item';
  const sw=document.createElement('span'); sw.className='swatch'; sw.style.background=color; item.appendChild(sw);
  item.appendChild(document.createTextNode(name)); legend.appendChild(item);
}}
select.addEventListener('change',render);
orderSelect.addEventListener('change',render); render();
</script>
</body>
</html>
"""


def main() -> int:
    args = parse_args()
    ensure_output_directories()
    output_dir = (
        args.output_dir.resolve() if args.output_dir else REACTION_SANKEY_OUTPUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog, _species, candidates, viability = load_inputs()
    selected = validate_and_select(candidates)
    viability_summary = build_viability_summary(viability)
    full_links = build_full_link_table(selected, catalog)
    focused = focused_reaction_table(selected)

    full_links.to_csv(output_dir / "full_sankey_links.csv", index=False)
    focused.to_csv(output_dir / "focused_sankey_reactions.csv", index=False)
    viability_summary.to_csv(output_dir / "viability_readout_summary.csv", index=False)
    figure_path(output_dir / "full_reaction_activity_sankey.html").write_text(
        html_document(selected, catalog, viability_summary), encoding="utf-8"
    )
    for condition in CONDITIONS:
        plot_focused_comparison(focused, viability_summary, condition, output_dir)

    print("Step 3B reaction-activity Sankey outputs written to:")
    print(output_dir)
    print("No ODE solves were required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

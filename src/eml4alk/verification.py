"""Check completed ensembles and compare a rerun with saved additional analyses.

Run with python -m eml4alk.verification --run-root results/runs/NAME
and optionally --compare-to PATH_TO_PREVIOUS_OUTPUTS.
"""

import argparse
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .data import load_training_data, CONDITION_COLUMNS
from .results import load_accepted_fits
from .provenance import build_run_metadata, write_run_metadata
from .drug_prediction import rank_within_fits, summarize_ranks, select_top_pairs


def check_figures(run_root):
    from PIL import Image

    files = []
    issues = []
    fonts = set()
    for root in [
        *run_root.glob("*/analysis/figures"),
        run_root / "validation/comparison",
    ]:
        for path in sorted(root.rglob("*")):
            if path.suffix not in {".png", ".pdf", ".svg"}:
                continue
            if path.suffix == ".png":
                with Image.open(path) as image:
                    image.verify()
            elif path.suffix == ".svg":
                ET.parse(path)
                if b"DejaVu" in path.read_bytes():
                    issues.append(f"Fallback font in {path}")
            else:
                names = {
                    n.decode("ascii")
                    for n in re.findall(
                        rb"/BaseFont\s*/([^\s/<>\[\]()]+)", path.read_bytes()
                    )
                }
                fonts.update(names)
                if not names or any("Arial" not in n for n in names):
                    issues.append(f"Unexpected PDF fonts in {path}: {names}")
            files.append(str(path.relative_to(run_root)))
    result = dict(
        status="passed" if not issues else "failed",
        files=len(files),
        counts={
            ext: sum(p.endswith(ext) for p in files) for ext in [".png", ".pdf", ".svg"]
        },
        pdf_fonts=sorted(fonts),
        issues=issues,
        checks=[
            "PNG decoding",
            "SVG XML parsing",
            "embedded PDF font names",
            "SVG fallback-font scan",
        ],
        layout_review="Representative Sankey, baseline and control figures inspected separately; this check does not certify every text layout.",
    )
    write_run_metadata(run_root / "validation/figure_validation.json", result)
    if issues:
        raise ValueError(issues)
    return result


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def preprocessing(repo, output):
    keys = [*CONDITION_COLUMNS, "concentration"]
    reference = read(repo / "results/reference/processed_training_data.csv")
    local = load_training_data(repo / "data/viability_data.csv")
    paired = reference.merge(
        local,
        on=keys,
        suffixes=("_reference", "_local"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    assert paired["_merge"].eq("both").all()
    paired["difference_pp"] = (
        paired.target_viability_local - paired.target_viability_reference
    )
    positive = paired.loc[paired.concentration > 0]
    paired.to_csv(output / "preprocessing_comparison.csv", index=False)
    return dict(
        n_positive_targets=len(positive),
        maximum_absolute_difference_pp=float(positive.difference_pp.abs().max()),
        rmse_difference_pp=float(np.sqrt(np.mean(positive.difference_pp**2))),
    )


def check_run(repo, run_root):
    output = run_root / "validation"
    output.mkdir(exist_ok=True)
    summary = {"preprocessing": preprocessing(repo, output), "models": {}}
    for model_name in ("hill", "mass_action"):
        tables = run_root / model_name / "analysis/tables"
        if not tables.exists():
            continue
        fits = load_accepted_fits(repo / "results/reference" / model_name)
        ids = {f.fit_id for f in fits}
        n = len(ids)
        dose = read(tables / "dose_response_predictions.csv")
        assert set(dose.fit_id) == ids
        assert not dose.duplicated(
            ["fit_id", *CONDITION_COLUMNS, "concentration"]
        ).any()
        assert np.isfinite(dose.predicted_viability).all()
        high_suffix = (
            "_high_inhibition"
            if (tables / "drug_pair_predictions_high_inhibition.csv").exists()
            else "_supplementary"
        )
        for suffix in ("", high_suffix, "_low_inhibition"):
            pairs = read(tables / f"drug_pair_predictions{suffix}.csv")
            assert set(pairs.fit_id) == ids and len(pairs) == n * 400
            assert not pairs.duplicated(
                ["fit_id", "variant", "scenario", "target_a", "target_b"]
            ).any()
            assert np.isfinite(pairs[["predicted_viability", "rank"]]).all().all()
            for _, group in pairs.groupby(["fit_id", "variant", "scenario"]):
                np.testing.assert_array_equal(
                    group.predicted_viability.rank(method="average").to_numpy(),
                    group["rank"].to_numpy(),
                )
            flux = read(tables / f"reaction_fluxes{suffix}.csv")
            assert set(flux.fit_id) == ids and np.isfinite(flux.mean_flux).all()
        sensitivity = read(tables / "sensitivity.csv")
        assert set(sensitivity.fit_id) == ids
        assert not sensitivity.duplicated(
            ["fit_id", "variant", "target_type", "target_name"]
        ).any()
        assert np.isfinite(sensitivity.sensitivity).all()
        expected = (
            n
            * 2
            * (
                len(fits[0].estimated_parameter_names)
                + len(fits[0].estimated_initial_names)
            )
        )
        assert len(sensitivity) == expected
        summary["models"][model_name] = dict(
            accepted_fits=n,
            dose_predictions=len(dose),
            pair_predictions_per_strength=n * 400,
            sensitivity_rows=len(sensitivity),
        )
    tables = run_root / "hill/analysis/tables"
    records = {
        "baseline": (
            "baseline_ensemble/viability_by_fit.csv",
            ["fit_id", "variant", "condition", "normalization"],
            42 * 2 * 6 * 2,
        ),
        "activity": (
            "reaction_flux/integrated_reaction_flux_by_fit.csv.gz",
            ["fit_id", "variant", "condition", "reaction_id"],
            42 * 2 * 6 * 45,
        ),
        "control": (
            "reaction_control/reaction_control_by_fit.csv.gz",
            ["fit_id", "variant", "condition", "reaction_id"],
            42 * 2 * 2 * 41,
        ),
        "swaps": (
            "mechanism_swaps/counterfactual_signals.csv",
            ["fit_id", "condition", "swap_mask"],
            42 * 2 * 8,
        ),
        "swap_control": (
            "mechanism_swaps/counterfactual_controls.csv",
            ["fit_id", "condition", "swap_mask", "reaction_id"],
            42 * 2 * 8 * 8,
        ),
    }
    summary["mechanistic"] = {}
    for name, (filename, keys, expected) in records.items():
        d = read(tables / filename)
        assert len(d) == expected, (name, len(d), expected)
        assert not d.duplicated(keys).any()
        assert d.fit_id.nunique() == 42
        numeric = d.select_dtypes(include="number").to_numpy()
        assert not np.isinf(numeric).any()
        summary["mechanistic"][name] = len(d)
    for family in [
        "baseline_ensemble",
        "reaction_flux",
        "reaction_control",
        "strong_reaction_inhibition",
    ]:
        candidates = list((tables / family).glob("*solver_diagnostics*"))
        if not candidates:
            candidates = list((tables / family).glob("*diagnostics.csv*"))
        for path in candidates:
            d = read(path)
            if "solver_success" in d:
                assert d.solver_success.all()
    manifest = json.loads((tables / "mechanism_swaps/run_manifest.json").read_text())
    assert manifest["n_ode_solves"] == 6048
    strict = json.loads((tables / "mechanism_swaps/strict_validation.json").read_text())
    assert strict["maximum_signal_relative_difference"] < 0.001
    assert strict["maximum_absolute_control_difference"] < 0.01
    summary["strict_mechanism_validation"] = strict
    differential = tables / "differential_activity/activity_contrasts.csv"
    if differential.exists():
        contrasts = read(differential)
        paired = read(tables / "differential_activity/paired_activities.csv")
        source = read(tables / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz")
        assert len(contrasts) == 40 and len(paired) == 1680
        assert not paired.duplicated(["condition", "reaction_id", "fit_id"]).any()
        for row in contrasts.itertuples(index=False):
            values = source[
                source.condition.eq(row.condition)
                & source.reaction_id.eq(row.reaction_id)
            ].pivot(
                index="fit_id",
                columns="variant",
                values="integrated_absolute_net_activity",
            )
            assert (
                len(values) == 42
                and np.isfinite(values).all().all()
                and (values > 0).all().all()
            )
            ratios = values.V3 / values.V1
            np.testing.assert_allclose(
                [row.q25_paired_ratio, row.median_paired_ratio, row.q75_paired_ratio],
                ratios.quantile([0.25, 0.5, 0.75]).to_numpy(),
                rtol=1e-14,
            )
            np.testing.assert_allclose(
                row.pooled_median_activity, np.median(values.to_numpy()), rtol=1e-14
            )
            np.testing.assert_allclose(
                row.log2_median_paired_ratio,
                np.log2(ratios.median()),
                rtol=1e-14,
                atol=1e-14,
            )
        summary["mechanistic"]["differential_activity_contrasts"] = len(contrasts)
    summary["status"] = "passed"
    write_run_metadata(output / "numerical_validation.json", summary)
    return summary


COMPARISONS = [
    (
        "baseline",
        "baseline_ensemble/viability_by_fit.csv",
        ["fit_id", "variant", "condition", "normalization"],
        ["mean_pAKT", "mean_pERK", "viability_percent"],
    ),
    (
        "activity",
        "reaction_flux/integrated_reaction_flux_by_fit.csv.gz",
        ["fit_id", "variant", "condition", "reaction_id"],
        ["integrated_absolute_net_activity", "integrated_net_flux"],
    ),
    (
        "control",
        "reaction_control/reaction_control_by_fit.csv.gz",
        ["fit_id", "variant", "condition", "reaction_id"],
        ["log_control_coefficient_pAKT", "log_control_coefficient_pERK"],
    ),
    (
        "strong",
        "strong_reaction_inhibition/selected_reaction_responses_by_fit.csv.gz",
        ["fit_id", "variant", "condition", "reaction_id", "reaction_scale_factor"],
        ["finite_log_response_pAKT", "finite_log_response_pERK"],
    ),
    (
        "swaps",
        "mechanism_swaps/counterfactual_signals.csv",
        ["fit_id", "condition", "swap_mask"],
        ["mean_pAKT", "mean_pERK", "mean_aPI3K"],
    ),
    (
        "swap_controls",
        "mechanism_swaps/counterfactual_controls.csv",
        ["fit_id", "condition", "swap_mask", "reaction_id"],
        ["control_pAKT", "control_pERK"],
    ),
    (
        "attribution",
        "mechanism_swaps/mechanism_attributions_by_fit.csv",
        ["fit_id", "condition", "metric", "block"],
        ["contribution_to_V3_minus_V1"],
    ),
    (
        "patterns",
        "mechanistic_consistency/variant_patterns_by_fit.csv",
        ["fit_id", "condition", "hypothesis"],
        ["contrast"],
    ),
]


def compare(run_root, previous):
    tables = run_root / "hill/analysis/tables"
    out = run_root / "validation/comparison"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, filename, keys, columns in COMPARISONS:
        old, new = read(previous / filename), read(tables / filename)
        missing = set(keys + columns) - set(new.columns)
        if missing:
            raise ValueError(f"{name}: missing {missing}")
        m = old[keys + columns].merge(
            new[keys + columns],
            on=keys,
            suffixes=("_previous", "_rerun"),
            validate="one_to_one",
            how="outer",
            indicator=True,
        )
        assert m["_merge"].eq("both").all(), name
        m = m.drop(columns="_merge")
        for col in columns:
            a, b = m[f"{col}_previous"], m[f"{col}_rerun"]
            valid = np.isfinite(a) & np.isfinite(b)
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), (
                name,
                col,
                "finite mask changed",
            )
            delta = b - a
            m[f"{col}_difference"] = delta
            scale = np.maximum(np.abs(a), 1e-12)
            relative = np.abs(delta) / scale
            is_control = "control" in col or "log_response" in col
            practical = 0.01 if is_control else 1e-9
            rows.append(
                dict(
                    analysis=name,
                    metric=col,
                    n=len(m),
                    n_finite=int(valid.sum()),
                    max_absolute_difference=float(delta[valid].abs().max()),
                    median_absolute_difference=float(delta[valid].abs().median()),
                    max_relative_difference=float(relative[valid].max()),
                    n_sign_reversals_beyond_margin=int(
                        (
                            (a > practical) & (b < -practical)
                            | (a < -practical) & (b > practical)
                        ).sum()
                    ),
                    practical_margin=practical,
                )
            )
        m.to_csv(
            out / f"{name}_comparison.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pattern_keys = ["fit_id", "condition", "hypothesis"]
    a, b = (
        read(previous / "mechanistic_consistency/variant_patterns_by_fit.csv"),
        read(tables / "mechanistic_consistency/variant_patterns_by_fit.csv"),
    )
    pattern = a.merge(
        b, on=pattern_keys, suffixes=("_previous", "_rerun"), validate="one_to_one"
    )
    pattern.to_csv(out / "pattern_classification_comparison.csv", index=False)
    pattern_summary = dict(
        n=len(pattern),
        direction_changes=int(
            (
                pattern.direction_support_previous != pattern.direction_support_rerun
            ).sum()
        ),
        practical_classification_changes=int(
            (pattern.status_previous != pattern.status_rerun).sum()
        ),
    )
    (out / "pattern_summary.json").write_text(
        json.dumps(pattern_summary, indent=2) + "\n"
    )
    association_file = "parameter_association/parameter_metric_associations.csv.gz"
    a, b = read(previous / association_file), read(tables / association_file)
    fields = ["variable", "metric_id", "spearman_rho", "passes_compact_summary_filter"]
    associations = a[fields].merge(
        b[fields],
        on=["variable", "metric_id"],
        suffixes=("_previous", "_rerun"),
        validate="one_to_one",
    )
    associations["rho_difference"] = (
        associations.spearman_rho_rerun - associations.spearman_rho_previous
    )
    associations.to_csv(
        out / "association_comparison.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (out / "association_summary.json").write_text(
        json.dumps(
            dict(
                n=len(associations),
                max_absolute_rho_difference=float(
                    associations.rho_difference.abs().max()
                ),
                compact_filter_changes=int(
                    (
                        associations.passes_compact_summary_filter_previous
                        != associations.passes_compact_summary_filter_rerun
                    ).sum()
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    # The historical pair grid covers 50–95% remaining activity. Match the
    # current 50% and 90% settings; an 80%-inhibition pair is outside that grid.
    scenarios = {
        "baseline": "pairwise",
        "alk80": "lor_80",
        "hrg": "hrg",
        "hrg_alk80": "hrg_lor_80",
    }
    grid_manifest = json.loads(
        (previous / "drug_pair_simulations/run_manifest.json").read_text()
    )
    order = {fit: i for i, fit in enumerate(grid_manifest["fit_order"])}
    pair_rows = []
    half_suffix = (
        "_supplementary"
        if (tables / "drug_pair_predictions_supplementary.csv").exists()
        else ""
    )
    for suffix, activity in [(half_suffix, 0.5), ("_low_inhibition", 0.9)]:
        d = read(tables / f"drug_pair_predictions{suffix}.csv")
        old_values = np.empty(len(d))
        i = int(
            np.argmin(np.abs(np.asarray(grid_manifest["grid_activity"]) - activity))
        )
        for (variant, scenario, a, b), group in d.groupby(
            ["variant", "scenario", "target_a", "target_b"]
        ):
            archive = (
                previous
                / "drug_pair_simulations"
                / variant
                / scenarios[scenario]
                / f"viability_{a}_{b}.npy"
            )
            values = np.load(archive, allow_pickle=False)
            old_values[group.index] = values[i, i, [order[f] for f in group.fit_id]]
        old = d.copy()
        old["predicted_viability"] = old_values
        old = rank_within_fits(old)
        paired = d.merge(
            old[
                [
                    "fit_id",
                    "variant",
                    "scenario",
                    "target_a",
                    "target_b",
                    "predicted_viability",
                    "rank",
                ]
            ],
            on=["fit_id", "variant", "scenario", "target_a", "target_b"],
            suffixes=("_rerun", "_previous"),
            validate="one_to_one",
        )
        paired["viability_difference"] = (
            paired.predicted_viability_rerun - paired.predicted_viability_previous
        )
        paired["rank_difference"] = paired.rank_rerun - paired.rank_previous
        paired.to_csv(
            out / f"pair_predictions{suffix}_comparison.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        new_ranks, old_ranks = summarize_ranks(d), summarize_ranks(old)
        new_top, old_top = (
            select_top_pairs(new_ranks, 10),
            select_top_pairs(old_ranks, 10),
        )
        for (variant, scenario), g in paired.groupby(["variant", "scenario"]):

            def pairs(frame):
                part = frame[frame.variant.eq(variant) & frame.scenario.eq(scenario)]
                return set(zip(part.target_a, part.target_b))

            pair_rows.append(
                dict(
                    remaining_activity=activity,
                    variant=variant,
                    scenario=scenario,
                    n_predictions=len(g),
                    maximum_viability_difference_pp=float(
                        g.viability_difference.abs().max()
                    ),
                    changed_fit_level_ranks=int(g.rank_difference.ne(0).sum()),
                    maximum_rank_difference=float(g.rank_difference.abs().max()),
                    top10_overlap=len(pairs(new_top) & pairs(old_top)),
                )
            )
    pd.DataFrame(pair_rows).to_csv(out / "pair_ranking_summary.csv", index=False)
    dose_new = read(tables / "dose_response_predictions.csv")
    dose_old = read(previous / "tables/dose_response_by_fit.csv.gz")
    keys = ["fit_id", *CONDITION_COLUMNS, "concentration"]
    dose = dose_new[keys + ["predicted_viability"]].merge(
        dose_old[keys + ["predicted_viability"]],
        on=keys,
        suffixes=("_rerun", "_previous"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    assert dose["_merge"].eq("both").all()
    dose["difference_pp"] = (
        dose.predicted_viability_rerun - dose.predicted_viability_previous
    )
    dose.to_csv(
        out / "dose_prediction_comparison.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (out / "coverage.json").write_text(
        json.dumps(
            dict(
                compared="All 42 Hill fits; matched definitions and conditions only",
                dose_rows=len(dose),
                dose_max_absolute_difference_pp=float(dose.difference_pp.abs().max()),
                pair_remaining_activities=[0.5, 0.9],
                not_compared=[
                    "80% pair inhibition: outside the historical 50–95% remaining-activity grid",
                    "Mass-action outputs: no historical saved analysis supplied",
                    "Student parameter sensitivity: differs from historical reaction-level control",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    run = args.run_root.resolve()
    summary = check_run(repo, run)
    if args.compare_to:
        print(compare(run, args.compare_to.resolve()).to_string(index=False))
        from .verification_plotting import plot_comparison

        plot_comparison(run / "validation/comparison")
    check_figures(run)
    files = [
        repo / "run_pipeline.py",
        repo / "config.yaml",
        *sorted((repo / "src").rglob("*.py")),
        *sorted((repo / "models").rglob("*.py")),
        *sorted((repo / "results/reference").rglob("*.npz")),
        *sorted((repo / "results/reference").rglob("*.csv")),
        repo / "data/viability_data.csv",
    ]
    provenance = build_run_metadata(
        project_root=repo, command=["verification"], hashed_files=files, run_id=run.name
    )
    provenance.update(
        status="verified",
        refitting=False,
        source_capture="post-run; uncommitted source hashes recorded",
    )
    write_run_metadata(run / "validation/source_manifest.json", provenance)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Check completed ensembles and compare a rerun with saved reaction activities.

Run with python -m eml4alk.verification --run-root results/runs/NAME
and optionally --compare-to PATH_TO_PREVIOUS_ANALYSIS_TABLES.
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


def check_figures(run_root, selected=None):
    from PIL import Image
    from pypdf import PdfReader

    files = []
    issues = []
    fonts = set()
    candidates = selected if selected is not None else [
        path for root in run_root.glob("*/analysis/figures")
        for path in root.rglob("*")
    ]
    if not candidates:
        raise ValueError("No exported figures found")
    for path in sorted(candidates):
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
            reader = PdfReader(path, strict=True)
            if not reader.pages:
                raise ValueError(f"PDF has no pages: {path}")
            for page in reader.pages:
                contents = page.get_contents()
                if contents is None or not contents.operations:
                    raise ValueError(f"PDF page has no drawable content: {path}")
            reader.close()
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
    if not files:
        raise ValueError("No exported figures found")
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
            "strict PDF parsing and content-stream decoding",
            "embedded PDF font names",
            "SVG fallback-font scan",
        ],
        layout_review="Text placement requires a separate visual review; this check covers file formats and fonts.",
    )
    write_run_metadata(run_root / "validation/figure_validation.json", result)
    if issues:
        raise ValueError(issues)
    return result


def read(path):
    path = Path(path)
    if not path.exists() and path.suffix == ".csv":
        path = path.with_suffix(".csv.gz")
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
    output.mkdir(parents=True, exist_ok=True)
    summary = {"preprocessing": preprocessing(repo, output), "models": {}}
    for model_name in ("hill", "mass_action"):
        tables = run_root / model_name / "analysis/tables"
        if not (tables / "dose_response_predictions.csv").exists() and not (tables / "dose_response_predictions.csv.gz").exists():
            continue
        archive = run_root / model_name
        if not (archive / "manifest.csv").exists():
            archive = repo / "results/reference" / model_name
        fits = load_accepted_fits(archive)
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
            if any((tables / f"drug_pair_predictions_high_inhibition{ext}").exists()
                   for ext in (".csv", ".csv.gz"))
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
    if (tables / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz").exists():
        summary["reaction_activity"] = check_reaction_activity(repo, run_root)
    if not summary["models"] and "reaction_activity" not in summary:
        raise ValueError("No complete manuscript or reaction-activity analysis found")
    summary["status"] = "passed"
    write_run_metadata(output / "numerical_validation.json", summary)
    return summary


# The selected existing model reactions; four previously omitted ERBB–Shc steps.
REACTION_IDS = (3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17,
                20, 21, 22, 23, 24, 25, 32, 35, 37, 39, 42, 44)
CONDITIONS = ("untreated", "alk_inhibition_80")
ACTIVITY = "integrated_absolute_net_activity"


def check_reaction_activity(repo, run_root):
    """Independently verify every plotted activity, paired ratio and summary."""
    from .mechanistic.workflow import validate_reference_run
    validate_reference_run(run_root, repo / "config.yaml")
    tables = run_root / "hill/analysis/tables"
    source = read(tables / "reaction_flux/integrated_reaction_flux_by_fit.csv.gz")
    source = source[source.condition.isin(CONDITIONS) & source.reaction_id.isin(REACTION_IDS)]
    ids = {fit.fit_id for fit in load_accepted_fits(repo / "results/reference/hill")}
    if len(ids) != 42:
        raise ValueError("Reaction activity requires the supplied 42 Hill fits")
    keys = ["condition", "reaction_id", "fit_id"]
    if source.duplicated(keys + ["variant"]).any():
        raise ValueError("Duplicate reaction activities")
    expected_index = pd.MultiIndex.from_product(
        [CONDITIONS, REACTION_IDS, sorted(ids)], names=keys).sort_values()
    values = source.pivot(index=keys, columns="variant", values=ACTIVITY)
    if set(values.columns) != {"V1", "V3"} or set(values.index) != set(expected_index):
        raise ValueError("Incomplete or mismatched reaction-activity ensemble")
    values = values.reindex(expected_index)
    if not np.isfinite(values).all().all() or (values <= 0).any().any():
        raise ValueError("Paired activities must be positive and finite")
    paired = read(tables / "differential_activity/paired_activities.csv").set_index(keys)
    if paired.index.has_duplicates or set(paired.index) != set(expected_index):
        raise ValueError("Incomplete paired-activity table")
    paired = paired.reindex(expected_index)
    np.testing.assert_allclose(paired[["V1", "V3"]], values[["V1", "V3"]], rtol=1e-10, atol=1e-12)
    ratios = values.V3 / values.V1
    np.testing.assert_allclose(paired.ratio_V3_over_V1, ratios, rtol=1e-10, atol=1e-12)
    summary = read(tables / "differential_activity/activity_contrasts.csv")
    summary_keys = ["condition", "reaction_id"]
    if summary.duplicated(summary_keys).any() or set(map(tuple, summary[summary_keys].to_numpy())) != set(pd.MultiIndex.from_product([CONDITIONS, REACTION_IDS])):
        raise ValueError("Incomplete reaction-activity summary")
    for row in summary.itertuples(index=False):
        activity = values.loc[(row.condition, row.reaction_id)]
        r = activity.V3 / activity.V1
        expected = [activity.V1.median(), activity.V3.median(),
                    np.median(activity.to_numpy()), *r.quantile([.25,.5,.75]),
                    np.log2(r.median())]
        actual = [row.median_activity_V1, row.median_activity_V3,
                  row.pooled_median_activity, row.q25_paired_ratio,
                  row.median_paired_ratio, row.q75_paired_ratio,
                  row.log2_median_paired_ratio]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        if (row.n_pairs, row.n_V3_greater, row.n_V3_lower) != (42, int((r > 1).sum()), int((r < 1).sum())):
            raise ValueError("Incorrect paired-activity counts")
    for path in (tables / "reaction_flux").glob("*diagnostics.csv*"):
        diagnostic = read(path)
        if "solver_success" in diagnostic and not diagnostic.solver_success.all():
            raise ValueError(f"Failed ODE solves in {path}")
    result = dict(status="passed", fits=42, conditions=list(CONDITIONS),
                  reaction_ids=list(REACTION_IDS), activity_rows=len(source),
                  paired_rows=len(paired), summary_rows=len(summary),
                  ratio_definition="V3 / V1 within each fit; no pseudocount",
                  tolerance=dict(rtol=1e-10, atol=1e-12))
    write_run_metadata(run_root / "validation/reaction_activity_validation.json", result)
    return result


def compare(run_root, previous):
    """Compare matching saved reaction summaries, including the original 20."""
    keys = ["condition", "reaction_id"]
    old = read(previous / "differential_activity/activity_contrasts.csv")
    new = read(run_root / "hill/analysis/tables/differential_activity/activity_contrasts.csv")
    matched = old.merge(new, on=keys, suffixes=("_previous", "_rerun"),
                        how="left", validate="one_to_one", indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("Previously displayed reactions are missing")
    rows = []
    for column in old.select_dtypes(include="number").columns.difference(["reaction_id"]):
        a, b = matched[f"{column}_previous"], matched[f"{column}_rerun"]
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)
        rows.append(dict(metric=column, matched_rows=len(a),
                         maximum_absolute_difference=float(np.max(np.abs(a-b)))))
    pair_keys = ["condition", "reaction_id", "fit_id"]
    old_pairs = read(previous / "differential_activity/paired_activities.csv")
    new_pairs = read(run_root / "hill/analysis/tables/differential_activity/paired_activities.csv")
    matched_pairs = old_pairs.merge(new_pairs, on=pair_keys,
                                   suffixes=("_previous", "_rerun"), how="left",
                                   validate="one_to_one", indicator=True)
    if not matched_pairs._merge.eq("both").all():
        raise ValueError("Previously paired fit activities are missing")
    for column in ("V1", "V3", "ratio_V3_over_V1"):
        a, b = matched_pairs[f"{column}_previous"], matched_pairs[f"{column}_rerun"]
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)
        rows.append(dict(metric=f"paired_{column}", matched_rows=len(a),
                         maximum_absolute_difference=float(np.max(np.abs(a-b)))))
    result = dict(status="passed", previous=str(previous), matched_reactions=int(old.reaction_id.nunique()),
                  matched_conditions=int(old.condition.nunique()), metrics=rows,
                  tolerance=dict(rtol=1e-7, atol=1e-10))
    write_run_metadata(run_root / "validation/original_activity_comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path, help="Previous analysis/tables directory")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    run = args.run_root.resolve()
    summary = check_run(repo, run)
    if args.compare_to:
        summary["comparison"] = compare(run, args.compare_to.resolve())
    check_figures(run)
    files = [repo / "run_pipeline.py", repo / "config.yaml", repo / "environment.yml",
             *sorted((repo / "src").rglob("*.py")),
             *sorted((repo / "models").rglob("*.py")),
             *sorted((repo / "results/reference").glob("*/*.npz")),
             *sorted((repo / "results/reference").glob("*/manifest.csv")),
             repo / "results/reference/processed_training_data.csv",
             repo / "data/viability_data.csv"]
    provenance = build_run_metadata(project_root=repo, command=["verification"],
                                    hashed_files=files, run_id=run.name)
    provenance.update(status="verified", source_capture="post-run source hashes")
    write_run_metadata(run / "validation/source_manifest.json", provenance)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Explicitly retain the two reaction-activity maps and their required sources."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .verification import (
    CONDITIONS, REACTION_IDS, check_figures, check_reaction_activity, read,
)

FIGURE_STEMS = (
    "Figure3A_reaction_activity_untreated",
    "Figure3B_reaction_activity_alk_inhibition_80",
)
TABLE_FILES = (
    "reaction_flux/integrated_reaction_flux_by_fit.csv.gz",
    "differential_activity/paired_activities.csv",
    "differential_activity/activity_contrasts.csv",
)
OPTIONAL_VALIDATION = (
    "original_activity_comparison.json", "layout_review.json",
    "combination_label_validation.json", "source_manifest.json",
    "numerical_reproduction.json", "full_manuscript_replot_validation.json",
)


def curate(run, destination, *, replace=False):
    """Copy an explicit selection into <destination>/hill, preserving fit archives."""
    run, destination = Path(run).resolve(), Path(destination).resolve()
    repo = Path(__file__).resolve().parents[2]
    base = run / "hill/analysis"
    selected = [base / "figures/differential_activity" / f"{stem}.{ext}"
                for stem in FIGURE_STEMS for ext in ("png", "pdf", "svg")]
    for source in selected:
        if not source.is_file():
            raise FileNotFoundError(source)
    metadata_path = base / "tables/differential_activity/validation.json"
    plot_validation = json.loads(metadata_path.read_text())
    source_activity = base / "tables" / TABLE_FILES[0]
    if plot_validation.get("source_sha256") != hashlib.sha256(source_activity.read_bytes()).hexdigest():
        raise ValueError("Plot source changed; redraw the reaction-activity maps before curation")
    expected = dict(n_pairs=2016, n_reaction_contexts=48, n_fits=42)
    if (plot_validation.get("status") != "passed"
            or any(plot_validation.get(k) != v for k, v in expected.items())
            or set(plot_validation.get("reaction_ids", [])) != set(REACTION_IDS)):
        raise ValueError("Plot metadata does not describe the complete adopted reaction ensemble")
    figure_hashes = plot_validation.get("figure_sha256", {})
    for source in selected:
        if figure_hashes.get(source.relative_to(base).as_posix()) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Figure is stale or unverified; redraw before curation: " + str(source))
    # Recheck the actual inputs, rather than trusting an old 'passed' JSON.
    numerical = check_reaction_activity(repo, run)
    figures = check_figures(run, selected=selected)
    payloads = {}
    origins = {}
    for source in selected:
        target = Path("figures") / source.name
        payloads[target] = source.read_bytes()
        origins[target] = source
    for name in TABLE_FILES:
        source = base / "tables" / name
        if not source.exists():
            source = source.with_suffix(".csv.gz")
        target = Path("tables") / name
        data = source.read_bytes()
        if name.startswith("reaction_flux/"):
            # Retain precisely the 42 x 2 x 2 x 24 plotted activities.
            frame = read(source)
            frame = frame[frame.condition.isin(CONDITIONS) & frame.reaction_id.isin(REACTION_IDS)]
            data = frame.to_csv(index=False).encode()
        elif source.suffix == ".gz":
            data = gzip.decompress(data)
        if target.suffix != ".gz":
            target = target.with_suffix(".csv.gz")
        payloads[target] = gzip.compress(data, mtime=0)
        origins[target] = source
    for name, record in (("reaction_activity_validation.json", numerical),
                         ("figure_validation.json", figures)):
        payloads[Path("validation") / name] = (json.dumps(record, indent=2) + "\n").encode()
    source = base / "tables/differential_activity/validation.json"
    plot_validation["curated_activity_source_sha256"] = hashlib.sha256(
        payloads[Path("tables/reaction_flux/integrated_reaction_flux_by_fit.csv.gz")]).hexdigest()
    target = Path("validation/activity_plot_metadata.json")
    payloads[target] = (json.dumps(plot_validation, indent=2) + "\n").encode()
    origins[target] = source
    for name in OPTIONAL_VALIDATION:
        source = run / "validation" / name
        if source.exists():
            target = Path("validation") / name
            payloads[target] = source.read_bytes()
            origins[target] = source
    entries = []
    for relative, data in sorted(payloads.items()):
        record = dict(path=str(relative), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        if relative in origins:
            source = origins[relative]
            record.update(source_path=str(source.relative_to(run)),
                          source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        entries.append(record)
    manifest = dict(run_id=run.name, files=entries,
                    selection="Two reaction-activity maps; 24 reactions in two conditions",
                    source_table_selection="42 fits x 2 variants x 2 conditions x 24 reactions",
                    csv_storage="lossless gzip; source activity table selected by condition and reaction",
                    redraw="Copy tables into a run's hill/analysis/tables, then run --stage mechanistic-plots",
                    automatic_reference_updates=False)
    payloads[Path("validation/artifact_manifest.json")] = (json.dumps(manifest, indent=2) + "\n").encode()
    targets = {destination / "hill" / rel: data for rel, data in payloads.items()}
    existing = [str(path) for path in targets if path.exists()]
    if existing and not replace:
        raise FileExistsError("Selected reference files already exist; use --replace to update explicitly: " + ", ".join(existing))
    # All validations and overwrite checks precede the first destination write.
    # Explicit replacement also removes optional records belonging to an older run.
    stale_records = [destination / "hill/validation" / name for name in OPTIONAL_VALIDATION
                     if Path("validation") / name not in payloads]
    if replace:
        for path in stale_records:
            if path.is_file():
                path.unlink()
    for target, data in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
    print(f"Curated {len(targets)} files into {destination / 'hill'}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results/reference")
    parser.add_argument("--replace", action="store_true",
                        help="Explicitly replace only the selected figures, tables and validation records")
    args = parser.parse_args()
    curate(args.run_root, args.destination, replace=args.replace)


if __name__ == "__main__":
    main()

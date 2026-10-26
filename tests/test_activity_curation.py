"""Reference selection must be explicit and preserve existing fit archives."""

import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from eml4alk import curation
from eml4alk.results import load_accepted_fits
from eml4alk.verification import CONDITIONS, REACTION_IDS

REPO = Path(__file__).resolve().parents[1]


class ActivityCuration(unittest.TestCase):
    def fixture(self, root):
        run = root / "run"
        tables = run / "hill/analysis/tables"
        source = tables / curation.TABLE_FILES[0]
        source.parent.mkdir(parents=True)
        ids = [f.fit_id for f in load_accepted_fits(REPO / "results/reference/hill")]
        rows = [dict(condition=c, reaction_id=r, fit_id=f, variant=v,
                     integrated_absolute_net_activity=(i + 1.) * (1.25 if v == "V3" else 1.))
                for c in (*CONDITIONS, "hrg") for r in (*REACTION_IDS, 1)
                for i, f in enumerate(ids) for v in ("V1", "V3")]
        data = pd.DataFrame(rows)
        data.to_csv(source, index=False)
        os.environ.setdefault("EML4ALK_ANALYSIS_DIR", str(tables.parent))
        from eml4alk.mechanistic.build_differential_activity_map import summarize
        paired, summary = summarize(data)
        (tables / "differential_activity").mkdir()
        paired.to_csv(tables / curation.TABLE_FILES[1], index=False)
        summary.to_csv(tables / curation.TABLE_FILES[2], index=False)
        (tables / "differential_activity/validation.json").write_text('{"status":"passed"}')
        (tables / "unrelated.csv").write_text("not selected")
        figures = run / "hill/analysis/figures/differential_activity"
        figures.mkdir(parents=True)
        for stem in curation.FIGURE_STEMS:
            for ext in ("png", "pdf", "svg"):
                (figures / f"{stem}.{ext}").write_bytes(b"tested separately")
        metadata = dict(status="passed", n_pairs=2016, n_reaction_contexts=48, n_fits=42,
                        reaction_ids=list(REACTION_IDS),
                        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        figure_sha256={str(p.relative_to(tables.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in figures.iterdir()})
        (tables / "differential_activity/validation.json").write_text(json.dumps(metadata))
        return run

    def test_selection_preserves_archives_and_requires_explicit_replace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            destination = root / "reference"
            (destination / "hill").mkdir(parents=True)
            archive = destination / "hill/fit.npz"
            archive.write_bytes(b"preserve archive")
            with patch.object(curation, "check_figures", return_value={"status": "passed"}):
                curation.curate(run, destination)
                with self.assertRaises(FileExistsError):
                    curation.curate(run, destination)
                stale = destination / "hill/validation/layout_review.json"
                stale.write_text('{"status":"passed","run_id":"old"}')
                curation.curate(run, destination, replace=True)
                self.assertFalse(stale.exists())
            self.assertEqual(archive.read_bytes(), b"preserve archive")
            self.assertEqual(len(list((destination / "hill/figures").iterdir())), 6)
            self.assertFalse((destination / "hill/tables/unrelated.csv").exists())
            saved = pd.read_csv(destination / "hill/tables" / curation.TABLE_FILES[0])
            self.assertEqual(len(saved), 4032)
            self.assertEqual(set(saved.condition), set(CONDITIONS))
            self.assertEqual(set(saved.reaction_id), set(REACTION_IDS))
            manifest = json.loads((destination / "hill/validation/artifact_manifest.json").read_text())
            self.assertTrue(all(not row["path"].endswith(".npz") for row in manifest["files"]))

    def test_corrupted_ratio_rejected_despite_cached_passed_record(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            path = run / "hill/analysis/tables" / curation.TABLE_FILES[1]
            paired = pd.read_csv(path)
            paired.loc[0, "ratio_V3_over_V1"] = 7.
            paired.to_csv(path, index=False)
            destination = root / "reference"
            with patch.object(curation, "check_figures", return_value={"status": "passed"}):
                with self.assertRaises(AssertionError):
                    curation.curate(run, destination)
            self.assertFalse(destination.exists())

    def test_changed_figure_rejected_before_reference_write(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            figure = next((run / "hill/analysis/figures").rglob("*.png"))
            figure.write_bytes(b"stale plot")
            with self.assertRaisesRegex(ValueError, "stale or unverified"):
                curation.curate(run, root / "reference")
            self.assertFalse((root / "reference").exists())

    def test_changed_source_requires_redraw(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            source = run / "hill/analysis/tables" / curation.TABLE_FILES[0]
            data = pd.read_csv(source)
            data.loc[0, "integrated_absolute_net_activity"] *= 2
            data.to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, "Plot source changed"):
                curation.curate(run, root / "reference")
            self.assertFalse((root / "reference").exists())

    def test_truncated_pdf_cannot_pass_font_name_scan(self):
        from eml4alk.verification import check_figures
        from pypdf.errors import PdfReadError
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            figure = root / "hill/analysis/figures/broken.pdf"
            figure.parent.mkdir(parents=True)
            figure.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /BaseFont /ArialMT >>\nendobj\n")
            with self.assertRaises(PdfReadError):
                check_figures(root)


if __name__ == "__main__":
    unittest.main()

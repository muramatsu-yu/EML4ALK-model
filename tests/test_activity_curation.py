"""Saving references must include every figure and preserve fit archives."""

import gzip
from pathlib import Path
import tempfile
import unittest

from eml4alk import curation


class ReferenceCuration(unittest.TestCase):
    def fixture(self, root):
        run = root / "run"
        for model in ("hill", "mass_action"):
            for source, _ in curation.selected_files(model):
                path = run / model / "analysis" / source
                path.parent.mkdir(parents=True, exist_ok=True)
                data = b"value\n0.1\n" if ".csv" in path.name else b"figure export"
                path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
            extra = run / model / "analysis/validation/report.json"
            extra.parent.mkdir(parents=True)
            extra.write_text('{"status":"passed"}')
        return run

    def test_complete_selection_and_lossless_tables_preserve_existing_fits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            destination = root / "reference"
            (destination / "hill").mkdir(parents=True)
            (destination / "hill/fit.npz").write_bytes(b"fit archive")
            (destination / "hill/manifest.csv").write_bytes(b"fit manifest")
            (destination / "processed_training_data.csv").write_bytes(b"training data")
            outputs = curation.curate(run, destination)
            self.assertEqual(len(outputs), 215)
            self.assertEqual(len(list((destination / "hill/figures").glob("*"))), 96)
            self.assertEqual(len(list((destination / "mass_action/figures").glob("*"))), 90)
            self.assertTrue((destination / "hill/figures/Figure3A_reaction_activity_untreated.png").exists())
            self.assertTrue((destination / "mass_action/figures/FigureS12_reaction_flux_change.svg").exists())
            self.assertEqual((destination / "hill/fit.npz").read_bytes(), b"fit archive")
            self.assertEqual((destination / "hill/manifest.csv").read_bytes(), b"fit manifest")
            self.assertEqual((destination / "processed_training_data.csv").read_bytes(), b"training data")
            self.assertFalse(list(destination.rglob("*.json")))
            for path in destination.glob("*/tables/**/*.csv.gz"):
                self.assertEqual(gzip.decompress(path.read_bytes()), b"value\n0.1\n")
            with self.assertRaises(FileExistsError):
                curation.curate(run, destination)
            curation.curate(run, destination, replace=True)

    def test_missing_last_figure_prevents_any_partial_save(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            (run / "mass_action/analysis/figures/FigureS12_reaction_flux_change.svg").unlink()
            with self.assertRaises(FileNotFoundError):
                curation.curate(run, root / "reference")
            self.assertFalse((root / "reference").exists())

    def test_compressed_source_tables_and_single_model_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = self.fixture(root)
            source = run / "mass_action/analysis/tables/sensitivity.csv"
            source.with_suffix(".csv.gz").write_bytes(gzip.compress(source.read_bytes()))
            source.unlink()
            curation.curate(run, root / "reference", models=("mass_action",))
            self.assertFalse((root / "reference/hill").exists())
            self.assertEqual(gzip.decompress((root / "reference/mass_action/tables/sensitivity.csv.gz").read_bytes()), b"value\n0.1\n")


if __name__ == "__main__":
    unittest.main()

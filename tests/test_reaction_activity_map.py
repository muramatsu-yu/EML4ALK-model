"""Reaction-map pairing and drawing regressions, without ODE solves."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from eml4alk.results import load_accepted_fits

REPOSITORY = Path(__file__).resolve().parents[1]


class ReactionActivityMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {
            "EML4ALK_ANALYSIS_DIR": cls.temporary.name,
            "EML4ALK_MODEL": "hill",
            "EML4ALK_CONFIG": str(REPOSITORY / "config.yaml"),
        }):
            cls.maps = importlib.import_module(
                "eml4alk.mechanistic.build_differential_activity_map"
            )
        cls.fit_ids = {
            name: tuple(fit.fit_id for fit in load_accepted_fits(
                REPOSITORY / "results/reference" / name, expected_model=name,
            ))
            for name in ("hill", "mass_action")
        }

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def use_model(self, name):
        return patch.multiple(self.maps, MODEL_NAME=name,
                              FIT_IDS=self.fit_ids[name], EXPECTED_FITS=len(self.fit_ids[name]))

    def activities(self, model_name="hill"):
        fit_ids = self.fit_ids[model_name]
        count = len(fit_ids)
        # The variants have the same marginal distribution but different pairing.
        # The paired median ratio therefore differs from the ratio of medians.
        return pd.DataFrame(
            {
                "condition": condition,
                "reaction_id": reaction,
                "fit_id": fit_id,
                "variant": variant,
                self.maps.ACTIVITY: float(
                    fit if variant == "V1" else (fit - 1 + count // 2) % count + 1
                ),
            }
            for condition in self.maps.CONDITIONS
            for reaction in self.maps.FOCUSED
            for fit, fit_id in enumerate(fit_ids, start=1)
            for variant in ("V1", "V3")
        )

    def test_complete_pairs_use_within_fit_ratios_and_pooled_width(self):
        for model_name, count, expected_pairs in (("hill", 42, 2016), ("mass_action", 43, 2064)):
            with self.subTest(model=model_name), self.use_model(model_name):
                pairs, summary = self.maps.summarize(self.activities(model_name))
                self.assertEqual(len(pairs), expected_pairs)
                self.assertEqual(len(summary), 48)
                values = np.arange(1, count + 1)
                expected = np.roll(values, -(count // 2)) / values
                self.assertTrue((summary.n_pairs == count).all())
                np.testing.assert_allclose(summary.median_paired_ratio, np.median(expected))
                # Every reaction pools both variants: 84 Hill or 86 mass-action observations.
                self.assertTrue((pairs.groupby(["condition", "reaction_id"])[["V1", "V3"]]
                                 .count().sum(axis=1) == 2 * count).all())
                np.testing.assert_allclose(summary.pooled_median_activity, (count + 1) / 2)
                self.assertNotEqual(float(summary.median_paired_ratio.iloc[0]), 1.0)

    def test_incomplete_duplicate_and_nonpositive_activities_are_rejected(self):
        for model_name in self.fit_ids:
            with self.subTest(model=model_name), self.use_model(model_name):
                source = self.activities(model_name)
                for bad in (source.iloc[1:], pd.concat([source, source.iloc[[0]]])):
                    with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                        self.maps.summarize(bad)
                for invalid in (0, -1, np.nan, np.inf):
                    bad = source.copy()
                    bad.loc[0, self.maps.ACTIVITY] = invalid
                    with self.subTest(value=invalid), self.assertRaises(ValueError):
                        self.maps.summarize(bad)

    def test_same_size_unrelated_ensemble_is_rejected(self):
        for model_name in self.fit_ids:
            with self.subTest(model=model_name), self.use_model(model_name):
                source = self.activities(model_name).replace(
                    {"fit_id": {self.fit_ids[model_name][0]: "unrelated_fit"}}
                )
                with self.assertRaisesRegex(ValueError, f"supplied {model_name} fit IDs"):
                    self.maps.summarize(source)

    def test_selected_model_loads_its_own_reference_ensemble_in_isolation(self):
        script = """
import json
from eml4alk.mechanistic.model_access import EXPECTED_FITS, FIT_IDS, REACTION_IDS, model, reference_fits
from eml4alk.mechanistic.paths import REFERENCE_FITS
print(json.dumps({
    "model": model().name,
    "fit_models": sorted({fit.model for fit in reference_fits()}),
    "expected": EXPECTED_FITS,
    "fit_ids": FIT_IDS,
    "reference": str(REFERENCE_FITS),
    "reaction_ids": REACTION_IDS,
}))
"""
        for model_name, count in (("hill", 42), ("mass_action", 43)):
            with self.subTest(model=model_name):
                result = subprocess.run(
                    [sys.executable, "-c", script], cwd=REPOSITORY,
                    env={**os.environ,
                         "PYTHONPATH": os.pathsep.join((str(REPOSITORY / "src"), str(REPOSITORY))),
                         "EML4ALK_MODEL": model_name,
                         "EML4ALK_CONFIG": str(REPOSITORY / "config.yaml"),
                         "EML4ALK_ANALYSIS_DIR": str(Path(self.temporary.name) / model_name)},
                    check=True, capture_output=True, text=True, timeout=30,
                )
                loaded = json.loads(result.stdout)
                self.assertEqual(loaded["model"], model_name)
                self.assertEqual(loaded["fit_models"], [model_name])
                self.assertEqual(loaded["expected"], count)
                self.assertEqual(tuple(loaded["fit_ids"]), self.fit_ids[model_name])
                self.assertEqual(len(loaded["fit_ids"]), count)
                self.assertEqual(Path(loaded["reference"]), REPOSITORY / "results/reference" / model_name)
                self.assertEqual(len(loaded["reaction_ids"]), 45)
                self.assertTrue(set(self.maps.FOCUSED).issubset(loaded["reaction_ids"]))

    def test_stronger_v3_is_blue_and_weaker_v3_is_red(self):
        norm = self.maps.Normalize(-2, 2)
        stronger = self.maps.CMAP(norm(np.log2(2.0)))
        weaker = self.maps.CMAP(norm(np.log2(0.5)))
        self.assertGreater(stronger[2], stronger[0])
        self.assertGreater(weaker[0], weaker[2])

    def test_activity_integrates_absolute_rate_before_time_integration(self):
        from eml4alk.mechanistic.run_reaction_flux_analysis import integrated_activity

        # A constant negative rate still has positive activity. A rate changing
        # linearly from -1 to +1 has zero signed integral but 900 units of activity.
        rates = np.vstack([-np.ones(1801), np.linspace(-1.0, 1.0, 1801)])
        np.testing.assert_allclose(integrated_activity(rates), [1800.0, 900.0])

    def test_both_erbb_shc_routes_reach_shared_gs(self):
        for receptor, reactions in (("pErbB1", (6, 7, 8)), ("pErbB2/3", (15, 16, 17))):
            expected = [f"{receptor} + Shc", f"{receptor}:Shc", f"{receptor}:pShc", "pShc:GS"]
            actual = [self.maps.EDGES[reaction][:2] for reaction in reactions]
            self.assertEqual(actual, list(zip(expected, expected[1:])))
        self.assertEqual(set(self.maps.EDGES), set(self.maps.FOCUSED))

    def test_network_requires_all_three_output_formats(self):
        with (
            patch.dict(self.maps.CONFIG["plotting"], {"formats": ["png"]}),
            patch.object(self.maps.pd, "read_csv") as read_source,
            self.assertRaisesRegex(ValueError, "png, pdf and svg"),
        ):
            self.maps.main()
        read_source.assert_not_called()

    def test_maps_keep_legends_but_have_no_figure_footer(self):
        _, summary = self.maps.summarize(self.activities())
        exports = []

        def capture(fig, destination):
            exports.append(Path(destination).stem)
            self.assertEqual(fig.texts, [fig._suptitle])
            texts = [text.get_text() for text in fig.axes[0].texts]
            self.assertIn("Width: square root of pooled median activity", texts)
            self.assertIn("Colour + labels: paired V3 / V1 activity", texts)
            for reaction in self.maps.FOCUSED:
                self.assertTrue(any(text.startswith(f"R{reaction}\n") for text in texts))

        with patch.object(self.maps, "save_figure", side_effect=capture):
            for condition in self.maps.CONDITIONS:
                self.maps.draw_map(summary, condition, 21.5, 2)
        self.assertEqual(exports, [
            "Figure3A_reaction_activity_untreated",
            "Figure3B_reaction_activity_alk_inhibition_80",
        ])


if __name__ == "__main__":
    unittest.main()

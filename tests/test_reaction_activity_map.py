"""Reaction-map pairing and drawing regressions, without ODE solves."""

import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class ReactionActivityMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {"EML4ALK_ANALYSIS_DIR": cls.temporary.name}):
            cls.maps = importlib.import_module(
                "eml4alk.mechanistic.build_differential_activity_map"
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def activities(self):
        return pd.DataFrame(
            {
                "condition": condition,
                "reaction_id": reaction,
                "fit_id": fit_id,
                "variant": variant,
                self.maps.ACTIVITY: float(fit if variant == "V1" else 43 - fit),
            }
            for condition in self.maps.CONDITIONS
            for reaction in self.maps.FOCUSED
            for fit, fit_id in enumerate(self.maps.FIT_IDS, start=1)
            for variant in ("V1", "V3")
        )

    def test_complete_pairs_use_within_fit_ratios_and_pooled_width(self):
        pairs, summary = self.maps.summarize(self.activities())
        self.assertEqual(len(pairs), 2016)
        self.assertEqual(len(summary), 48)
        expected = (43 - np.arange(1, 43)) / np.arange(1, 43)
        self.assertTrue((summary.n_pairs == 42).all())
        np.testing.assert_allclose(summary.median_paired_ratio, np.median(expected))
        np.testing.assert_allclose(summary.pooled_median_activity, 21.5)
        self.assertNotEqual(float(summary.median_paired_ratio.iloc[0]), 1.0)

    def test_incomplete_duplicate_and_nonpositive_activities_are_rejected(self):
        source = self.activities()
        for bad in (source.iloc[1:], pd.concat([source, source.iloc[[0]]])):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                self.maps.summarize(bad)
        for invalid in (0, -1, np.nan, np.inf):
            bad = source.copy()
            bad.loc[0, self.maps.ACTIVITY] = invalid
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.maps.summarize(bad)

    def test_same_size_unrelated_ensemble_is_rejected(self):
        source = self.activities().replace(
            {"fit_id": {self.maps.FIT_IDS[0]: "unrelated_fit"}}
        )
        with self.assertRaisesRegex(ValueError, "supplied Hill fit IDs"):
            self.maps.summarize(source)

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

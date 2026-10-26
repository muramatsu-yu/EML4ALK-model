"""Typography regressions for colored protein labels in manuscript figures."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd

from eml4alk import plotting
from eml4alk.publication_style import TARGET_COLORS, color_target_labels


class PathwayLabelTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_rotated_labels_keep_text_geometry_and_token_colors(self):
        labels = ["pALK + pAKT", "pErbB2_3 + pShc_GS", "pALK only (80%)", "ALK only (80%)", "pERK"]
        for rotation in (45, 55, 90):
            with self.subTest(rotation=rotation):
                fig, ax = plt.subplots()
                ax.set_xticks(range(len(labels)), labels, rotation=rotation, ha="right")
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                bounds = [label.get_window_extent(renderer).bounds for label in ax.get_xticklabels()]
                color_target_labels(ax)
                color_target_labels(ax)  # Reapplying styling must not duplicate text.
                calls = []
                draw_text = renderer.draw_text

                def capture(gc, x, y, text, *args, **kwargs):
                    calls.append((text, gc.get_rgb()))
                    return draw_text(gc, x, y, text, *args, **kwargs)

                with patch.object(renderer, "draw_text", side_effect=capture):
                    fig.canvas.draw()
                self.assertEqual([label.get_text() for label in ax.get_xticklabels()], labels)
                for label, expected in zip(ax.get_xticklabels(), bounds):
                    np.testing.assert_allclose(label.get_window_extent(renderer).bounds, expected)
                    self.assertEqual(label.get_rotation(), rotation)
                    self.assertEqual(label.get_fontfamily(), ["Arial"])
                for target in ("pALK", "pAKT", "pErbB2_3", "pShc_GS", "pERK"):
                    matches = [color for text, color in calls if text == target]
                    self.assertTrue(matches, target)
                    for color in matches:
                        self.assertEqual(to_rgba(color), to_rgba(TARGET_COLORS[target]))
                for color in [color for text, color in calls if text == "ALK"]:
                    self.assertEqual(to_rgba(color), to_rgba(TARGET_COLORS["pALK"]))
                self.assertTrue(any(text == "ALK" for text, _ in calls))
                for plain in (" + ", " only (80%)"):
                    matches = [color for text, color in calls if text == plain]
                    self.assertTrue(matches, plain)
                    self.assertTrue(all(to_rgba(color) == to_rgba("black") for color in matches))
                self.assertEqual(sum(text == " + " for text, _ in calls), 2)

    def test_all_formats_keep_pathway_colors(self):
        fig, ax = plt.subplots()
        ax.set_xticks([0, 1], ["pALK + pAKT", "pAKT + pERK"], rotation=55, ha="right")
        color_target_labels(ax)
        fig.tight_layout()
        with tempfile.TemporaryDirectory() as temporary:
            paths = plotting._save(fig, Path(temporary) / "labels", ("png", "pdf", "svg"), 100)
            self.assertEqual(paths[0].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertTrue(paths[1].read_bytes().startswith(b"%PDF-"))
            svg = paths[2].read_text()
            for color in TARGET_COLORS.values():
                self.assertIn(color.lower(), svg)
            self.assertIn("ArialMT", svg)

    def test_plot_entry_points_color_labels_without_changing_rank_data(self):
        pairs = [("pALK", "pAKT"), ("pAKT", "pERK"), ("pALK", "pERK")]
        ranked = pd.DataFrame([
            dict(fit_id=str(fit), seed=fit, variant=variant, scenario="baseline",
                 target_a=a, target_b=b, rank=rank + 1)
            for variant in ("V1", "V3") for fit in (0, 1)
            for rank, (a, b) in enumerate(pairs)
        ])
        original = ranked.copy(deep=True)
        summary = ranked.groupby(["variant", "scenario", "target_a", "target_b"], as_index=False)["rank"].mean()
        summary = summary.rename(columns={"rank": "mean_rank"})
        figures = []

        def capture(fig, *args, **kwargs):
            figures.append(fig)
            return []

        with patch.object(plotting, "_save", side_effect=capture):
            plotting.plot_rank_summaries(summary, Path("unused"), ranked_predictions=ranked, top_n=3)
            plotting.plot_parameter_set_rank_heatmaps(ranked, Path("unused"))
            fluxes = pd.DataFrame([
                dict(fit_id=str(fit), variant=variant, scenario="baseline",
                     condition=" + ".join(pair), condition_order=index,
                     is_matched_control=False, reaction=3, matched_change_percent=-10.)
                for variant in ("V1", "V3") for fit in (0, 1)
                for index, pair in enumerate(pairs)
            ])
            flux_original = fluxes.copy(deep=True)
            plotting.plot_reaction_fluxes(fluxes, Path("unused"), reactions=(3,))
            pd.testing.assert_frame_equal(fluxes, flux_original)
        expected = [" + ".join(pair) for pair in pairs]
        colored_axes = 0
        for fig in figures:
            fig.canvas.draw()
            for ax in fig.axes:
                if not ax.get_visible():
                    continue
                labels = ax.get_xticklabels()
                if labels and " + " in labels[0].get_text():
                    colored_axes += 1
                    self.assertEqual([label.get_text() for label in labels], expected)
                    self.assertTrue(all(type(label).__name__ == "_PathwayText" for label in labels), (fig.number, ax.get_title(), [type(label).__name__ for label in labels]))
        self.assertEqual(colored_axes, 5)
        pd.testing.assert_frame_equal(ranked, original)


if __name__ == "__main__":
    unittest.main()

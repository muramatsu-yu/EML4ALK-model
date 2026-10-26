"""Regression checks for the added pipeline entry points (no ODE solves)."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from eml4alk import pipeline
from eml4alk.config import load_config


REPOSITORY = Path(__file__).resolve().parents[1]


class PipelineEntryPoints(unittest.TestCase):
    def test_student_redraw_returns_after_generating_plots(self):
        """The original plots stage must not fall into mechanistic dispatch."""
        config = load_config(REPOSITORY / "config.yaml")
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(pipeline, "_read_plot_csv", return_value=pd.DataFrame())
            )
            stack.enter_context(
                patch.object(pipeline, "_load_plot_fits", return_value=[])
            )
            stack.enter_context(patch.object(pipeline.ModelAdapter, "load"))
            stack.enter_context(patch.object(pipeline.SimulationEngine, "from_config"))
            stack.enter_context(
                patch.object(
                    pipeline, "simulate_time_courses", return_value=(None, None)
                )
            )
            draw = stack.enter_context(patch.object(pipeline, "_generate_plots"))
            run = Path("unused_test_run")
            self.assertEqual(pipeline._replot_saved_run(run, ["hill"], config), run)
            draw.assert_called_once()

    def test_mechanistic_redraw_preserves_training_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((REPOSITORY / "config.yaml").read_text())
            config["project"]["results_directory"] = str(root / "results")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            run = root / "results/runs/saved"
            (run / "hill/analysis/tables").mkdir(parents=True)
            training = run / "processed_training_data.csv"
            training.write_bytes(b"preserve this existing training table\n")
            with (
                patch("eml4alk.mechanistic.workflow.run_mechanistic") as dispatch,
                patch.object(
                    pipeline,
                    "load_accepted_fits",
                    side_effect=AssertionError("Unexpected reference reload"),
                ),
            ):
                result = pipeline.run_pipeline(
                    config_path=config_path,
                    estimate=False,
                    model_selection="hill",
                    stage="mechanistic-plots",
                    run_id="saved",
                )
            self.assertEqual(result, run)
            dispatch.assert_called_once_with(run, config_path, plots_only=True)
            self.assertEqual(
                training.read_bytes(), b"preserve this existing training table\n"
            )

    def test_mechanistic_redraw_rejects_missing_run_without_creating_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((REPOSITORY / "config.yaml").read_text())
            config["project"]["results_directory"] = str(root / "results")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(
                pipeline.PipelineError, "Missing saved Hill analysis"
            ):
                pipeline.run_pipeline(
                    config_path=config_path,
                    estimate=False,
                    model_selection="hill",
                    stage="mechanistic-plots",
                    run_id="absent",
                )
            self.assertFalse((root / "results/runs/absent").exists())

    def test_mass_action_estimation_keeps_original_all_stage(self):
        """The Hill activity restriction must not block mass-action estimation."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((REPOSITORY / "config.yaml").read_text())
            config["project"]["results_directory"] = str(root / "results")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with (
                patch.object(pipeline, "load_training_data", return_value=pd.DataFrame({"x": [1]})),
                patch.object(pipeline, "run_estimation", return_value=[]) as estimate,
                patch.object(pipeline.ModelAdapter, "load"),
                patch.object(pipeline.SimulationEngine, "from_config"),
                patch.object(pipeline, "_write_prediction_outputs", return_value=({}, object())),
                patch.object(pipeline, "_write_sensitivity_outputs", return_value={}),
                patch.object(pipeline, "_generate_plots"),
                patch("eml4alk.mechanistic.workflow.run_mechanistic") as activity,
            ):
                pipeline.run_pipeline(config_path=config_path, estimate=True,
                                      model_selection="mass_action", stage="all", run_id="new_fits")
            self.assertEqual(estimate.call_args.kwargs["model_name"], "mass_action")
            activity.assert_not_called()

    def test_new_estimation_cannot_silently_use_reference_mechanistic_fits(self):
        with self.assertRaisesRegex(pipeline.PipelineError, "supplied 42 Hill fits"):
            pipeline.run_pipeline(
                config_path=REPOSITORY / "config.yaml",
                estimate=True,
                model_selection="hill",
                stage="all",
                run_id="new_fits",
            )


if __name__ == "__main__":
    unittest.main()

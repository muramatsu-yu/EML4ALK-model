"""Regression checks for the added pipeline entry points (no ODE solves)."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import call, patch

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
            dispatch.assert_called_once_with(run, config_path, model_name="hill", plots_only=True)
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
                pipeline.PipelineError, "Missing saved hill analysis"
            ):
                pipeline.run_pipeline(
                    config_path=config_path,
                    estimate=False,
                    model_selection="hill",
                    stage="mechanistic-plots",
                    run_id="absent",
                )
            self.assertFalse((root / "results/runs/absent").exists())

    def test_estimation_keeps_original_all_stage_for_every_model_selection(self):
        """New fits feed the original analyses without loading reference fits."""
        for selection, models in (
            ("all", ("hill", "mass_action")),
            ("hill", ("hill",)),
            ("mass_action", ("mass_action",)),
        ):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = json.loads((REPOSITORY / "config.yaml").read_text())
                config["project"]["results_directory"] = str(root / "results")
                config_path = root / "config.json"
                config_path.write_text(json.dumps(config))
                run = root / "results/runs/new_fits"
                training = pd.DataFrame({"x": [1]})
                fits = {model: [object()] for model in models}
                time_courses = object()
                prediction_tables = {"new_estimates": object()}
                sensitivity_tables = {"new_estimates": object()}
                with (
                    patch.object(pipeline, "load_training_data", return_value=training) as preprocess,
                    patch.object(
                        pipeline, "run_estimation",
                        side_effect=lambda **kwargs: fits[kwargs["model_name"]],
                    ) as estimate,
                    patch.object(pipeline.ModelAdapter, "load"),
                    patch.object(pipeline.SimulationEngine, "from_config"),
                    patch.object(
                        pipeline, "_write_prediction_outputs",
                        return_value=(prediction_tables, time_courses),
                    ) as prediction,
                    patch.object(
                        pipeline, "_write_sensitivity_outputs", return_value=sensitivity_tables,
                    ) as sensitivity,
                    patch.object(pipeline, "_generate_plots") as plots,
                    patch.object(
                        pipeline, "load_accepted_fits",
                        side_effect=AssertionError("Estimation must not load reference fits"),
                    ),
                    patch(
                        "eml4alk.mechanistic.workflow.validate_reference_run",
                        side_effect=AssertionError("Estimation must not validate against reference fits"),
                    ),
                    patch("eml4alk.mechanistic.workflow.run_mechanistic") as activity,
                ):
                    result = pipeline.run_pipeline(
                        config_path=config_path, estimate=True, model_selection=selection,
                        stage="all", run_id="new_fits",
                    )
                self.assertEqual(result, run)
                preprocess.assert_called_once()
                self.assertEqual(estimate.call_count, len(models))
                self.assertEqual(prediction.call_count, len(models))
                self.assertEqual(sensitivity.call_count, len(models))
                self.assertEqual(plots.call_count, len(models))
                for index, model in enumerate(models):
                    estimation = estimate.call_args_list[index].kwargs
                    self.assertEqual(estimation["model_name"], model)
                    self.assertEqual(estimation["output_directory"], run / model)
                    self.assertIs(estimation["training_data"], training)
                    self.assertIs(prediction.call_args_list[index].kwargs["fits"], fits[model])
                    self.assertIs(sensitivity.call_args_list[index].kwargs["fits"], fits[model])
                    drawing = plots.call_args_list[index].kwargs
                    self.assertIs(drawing["processed"], training)
                    self.assertIs(drawing["time_courses"], time_courses)
                    self.assertIs(drawing["prediction_tables"], prediction_tables)
                    self.assertIs(drawing["sensitivity_tables"], sensitivity_tables)
                activity.assert_not_called()

    def test_reference_all_stage_still_runs_reaction_activity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((REPOSITORY / "config.yaml").read_text())
            config["project"]["results_directory"] = str(root / "results")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            run = root / "results/runs/reference_analysis"
            with (
                patch.object(pipeline.pd, "read_csv", return_value=pd.DataFrame({"x": [1]})),
                patch.object(pipeline, "load_accepted_fits", return_value=[]) as fits,
                patch.object(
                    pipeline, "run_estimation",
                    side_effect=AssertionError("Reference analysis must not estimate fits"),
                ),
                patch.object(pipeline.ModelAdapter, "load"),
                patch.object(pipeline.SimulationEngine, "from_config"),
                patch.object(pipeline, "_write_prediction_outputs", return_value=({}, object())),
                patch.object(pipeline, "_write_sensitivity_outputs", return_value={}),
                patch.object(pipeline, "_generate_plots") as plots,
                patch("eml4alk.mechanistic.workflow.validate_reference_run") as validate,
                patch("eml4alk.mechanistic.workflow.run_mechanistic") as activity,
            ):
                pipeline.run_pipeline(
                    config_path=config_path, estimate=False, model_selection="all",
                    stage="all", run_id="reference_analysis",
                )
            self.assertEqual(fits.call_count, 2)
            self.assertEqual(plots.call_count, 2)
            self.assertEqual(validate.call_args_list, [
                call(run, config_path, model_name=model) for model in ("hill", "mass_action")
            ])
            self.assertEqual(activity.call_args_list, [
                call(run, config_path, model_name=model) for model in ("hill", "mass_action")
            ])

    def test_activity_stages_dispatch_selected_models_after_all_validations(self):
        for stage in ("mechanistic", "mechanistic-plots"):
            for selection, models in (("all", ("hill", "mass_action")),
                                      ("hill", ("hill",)), ("mass_action", ("mass_action",))):
                with self.subTest(stage=stage, selection=selection), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    config = json.loads((REPOSITORY / "config.yaml").read_text())
                    config["project"]["results_directory"] = str(root / "results")
                    config_path = root / "config.json"
                    config_path.write_text(json.dumps(config))
                    run = root / "results/runs/activity"
                    for model in models:
                        (run / model / "analysis/tables").mkdir(parents=True)
                    events = []
                    with (
                        patch("eml4alk.mechanistic.workflow.validate_reference_run",
                              side_effect=lambda *args, **kwargs: events.append(("validate", kwargs["model_name"]))),
                        patch("eml4alk.mechanistic.workflow.run_mechanistic",
                              side_effect=lambda *args, **kwargs: events.append(("run", kwargs["model_name"]))) as activity,
                    ):
                        pipeline.run_pipeline(
                            config_path=config_path, estimate=False, model_selection=selection,
                            stage=stage, run_id="activity",
                        )
                    self.assertEqual(events, [("validate", model) for model in models]
                                     + [("run", model) for model in models])
                    self.assertEqual(activity.call_args_list, [
                        call(run, config_path, model_name=model, plots_only=stage == "mechanistic-plots")
                        for model in models
                    ])

    def test_second_model_estimated_archives_prevent_all_activity_work(self):
        for stage in ("all", "mechanistic", "mechanistic-plots"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = json.loads((REPOSITORY / "config.yaml").read_text())
                config["project"]["results_directory"] = str(root / "results")
                config_path = root / "config.json"
                config_path.write_text(json.dumps(config))
                run = root / "results/runs/mixed"
                (run / "hill/analysis/tables").mkdir(parents=True)
                (run / "mass_action").mkdir()
                (run / "mass_action/manifest.csv").write_text("estimated archives")
                with (
                    patch("eml4alk.mechanistic.workflow.run_mechanistic") as activity,
                    patch.object(pipeline, "_write_prediction_outputs") as prediction,
                ):
                    with self.assertRaisesRegex(ValueError, "estimated fit archives"):
                        pipeline.run_pipeline(
                            config_path=config_path, estimate=False, model_selection="all",
                            stage=stage, run_id="mixed",
                        )
                activity.assert_not_called()
                prediction.assert_not_called()
                self.assertFalse((run / "processed_training_data.csv").exists())

    def test_explicit_reaction_activity_cannot_use_new_estimation(self):
        for stage in ("mechanistic", "mechanistic-plots"):
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(pipeline.PipelineError, "supplied reference fits"):
                    pipeline.run_pipeline(
                        config_path=REPOSITORY / "config.yaml",
                        estimate=True,
                        model_selection="hill",
                        stage=stage,
                        run_id="new_fits",
                    )


if __name__ == "__main__":
    unittest.main()

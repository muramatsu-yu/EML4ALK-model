"""Regression checks for the model-specific reaction-activity workflow."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from eml4alk.mechanistic import workflow

REPOSITORY = Path(__file__).resolve().parents[1]
MODELS = ("hill", "mass_action")


class ReactionActivityWorkflow(unittest.TestCase):
    def test_estimated_run_rejected_before_analysis_outputs(self):
        for model in MODELS:
            for marker in ("manifest.csv", "fit_seed001.npz"):
                with self.subTest(model=model, marker=marker), tempfile.TemporaryDirectory() as temporary:
                    run = Path(temporary)
                    (run / model).mkdir()
                    (run / model / marker).write_text("estimated archives\n")
                    with patch.object(workflow.subprocess, "run") as execute:
                        with self.assertRaisesRegex(ValueError, "estimated fit archives"):
                            workflow.run_mechanistic(run, REPOSITORY / "config.yaml", model_name=model)
                    execute.assert_not_called()
                    self.assertFalse((run / model / "analysis").exists())

    def test_compressed_parameter_tables_cannot_bypass_model_fit_validation(self):
        for model in MODELS:
            expected = pd.DataFrame([dict(model=model, fit_id="fit_seed001", seed=1,
                                          parameter_type="parameter", parameter_name="k1", value=1.0)])
            mismatched = expected.assign(value=2.0)
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                run = Path(temporary)
                tables = run / model / "analysis/tables"
                tables.mkdir(parents=True)
                compressed = tables / "fitted_parameters.csv.gz"
                with (
                    patch("eml4alk.results.load_accepted_fits", return_value=[]) as load,
                    patch("eml4alk.results.parameter_long_table", return_value=expected),
                ):
                    mismatched.to_csv(compressed, index=False)
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        workflow.validate_reference_run(run, REPOSITORY / "config.yaml", model_name=model)
                    expected.to_csv(tables / "fitted_parameters.csv", index=False)
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        workflow.validate_reference_run(run, REPOSITORY / "config.yaml", model_name=model)
                    expected.to_csv(compressed, index=False)
                    workflow.validate_reference_run(run, REPOSITORY / "config.yaml", model_name=model)
                self.assertEqual(load.call_args.args[0], REPOSITORY / "results/reference" / model)
                self.assertEqual(load.call_args.kwargs["expected_model"], model)

    def test_another_models_estimates_do_not_change_selected_reference_analysis(self):
        for model, other in (("hill", "mass_action"), ("mass_action", "hill")):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                run = Path(temporary)
                (run / other).mkdir()
                (run / other / "manifest.csv").write_text("estimated archives")
                workflow.validate_reference_run(run, REPOSITORY / "config.yaml", model_name=model)

    def test_only_activity_stages_are_dispatched_with_model_specific_paths(self):
        for model in MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                run = Path(temporary)
                with (
                    patch.object(workflow, "validate_reference_run") as validate,
                    patch.object(workflow.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as execute,
                ):
                    workflow.run_mechanistic(run, REPOSITORY / "config.yaml", model_name=model)
                validate.assert_called_once_with(run, REPOSITORY / "config.yaml", model_name=model)
                modules = [call.args[0][-1] for call in execute.call_args_list]
                self.assertEqual(modules, [
                    "eml4alk.mechanistic.run_reaction_flux_analysis",
                    "eml4alk.mechanistic.build_differential_activity_map",
                ])
                for invocation in execute.call_args_list:
                    env = invocation.kwargs["env"]
                    self.assertEqual(env["EML4ALK_MODEL"], model)
                    self.assertEqual(env["EML4ALK_ANALYSIS_DIR"], str(run / model / "analysis"))
                    self.assertEqual(env["EML4ALK_CONFIG"], str(REPOSITORY / "config.yaml"))

    def test_redraw_does_not_dispatch_activity_calculation(self):
        for model in MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                with (
                    patch.object(workflow, "validate_reference_run"),
                    patch.object(workflow.subprocess, "run") as execute,
                ):
                    workflow.run_mechanistic(Path(temporary), REPOSITORY / "config.yaml",
                                             model_name=model, plots_only=True)
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(execute.call_args.args[0][-1],
                                 "eml4alk.mechanistic.build_differential_activity_map")


if __name__ == "__main__":
    unittest.main()

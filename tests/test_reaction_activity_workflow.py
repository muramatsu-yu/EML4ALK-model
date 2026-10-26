"""Regression checks for the limited reaction-activity workflow."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from eml4alk.mechanistic import workflow

REPOSITORY = Path(__file__).resolve().parents[1]


class ReactionActivityWorkflow(unittest.TestCase):
    def test_estimated_run_rejected_before_analysis_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "hill").mkdir()
            (run / "hill/manifest.csv").write_text("estimated archives\n")
            with patch.object(workflow.subprocess, "run") as execute:
                with self.assertRaisesRegex(ValueError, "estimated fit archives"):
                    workflow.run_mechanistic(run, REPOSITORY / "config.yaml")
            execute.assert_not_called()
            self.assertFalse((run / "hill/analysis").exists())

    def test_compressed_parameter_tables_cannot_bypass_fit_validation(self):
        expected = pd.DataFrame([dict(model="hill", fit_id="fit_seed001", seed=1,
                                      parameter_type="parameter", parameter_name="k1", value=1.0)])
        mismatched = expected.assign(value=2.0)
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            tables = run / "hill/analysis/tables"
            tables.mkdir(parents=True)
            compressed = tables / "fitted_parameters.csv.gz"
            with (
                patch("eml4alk.results.load_accepted_fits", return_value=[]),
                patch("eml4alk.results.parameter_long_table", return_value=expected),
            ):
                mismatched.to_csv(compressed, index=False)
                with self.assertRaisesRegex(ValueError, "do not match"):
                    workflow.validate_reference_run(run, REPOSITORY / "config.yaml")
                expected.to_csv(tables / "fitted_parameters.csv", index=False)
                with self.assertRaisesRegex(ValueError, "do not match"):
                    workflow.validate_reference_run(run, REPOSITORY / "config.yaml")
                expected.to_csv(compressed, index=False)
                workflow.validate_reference_run(run, REPOSITORY / "config.yaml")

    def test_only_activity_stages_are_dispatched(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(workflow, "validate_reference_run"),
                patch.object(workflow.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as execute,
            ):
                workflow.run_mechanistic(Path(temporary), REPOSITORY / "config.yaml")
            modules = [call.args[0][-1] for call in execute.call_args_list]
            self.assertEqual(modules, [
                "eml4alk.mechanistic.run_reaction_flux_analysis",
                "eml4alk.mechanistic.build_differential_activity_map",
            ])

    def test_redraw_does_not_dispatch_activity_calculation(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(workflow, "validate_reference_run"),
                patch.object(workflow.subprocess, "run") as execute,
            ):
                workflow.run_mechanistic(Path(temporary), REPOSITORY / "config.yaml", plots_only=True)
            self.assertEqual(execute.call_count, 1)
            self.assertEqual(execute.call_args.args[0][-1],
                             "eml4alk.mechanistic.build_differential_activity_map")



if __name__ == "__main__":
    unittest.main()

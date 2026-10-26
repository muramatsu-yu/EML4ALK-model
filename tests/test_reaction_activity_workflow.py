"""Regression checks for the limited reaction-activity workflow."""

import os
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
                patch.object(workflow, "build_run_metadata", return_value={}),
                patch.object(workflow.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as execute,
                patch.dict(os.environ, {"EML4ALK_MECHANISTIC_FROM": "dictionary"}),
            ):
                workflow.run_mechanistic(Path(temporary), REPOSITORY / "config.yaml")
            modules = [call.args[0][-1] for call in execute.call_args_list]
            self.assertEqual(modules, [
                "eml4alk.mechanistic.build_model_dictionary",
                "eml4alk.mechanistic.run_reaction_flux_analysis",
                "eml4alk.mechanistic.build_differential_activity_map",
            ])

    def test_saved_activities_require_exact_fit_context_coverage(self):
        os.environ.setdefault("EML4ALK_ANALYSIS_DIR", str(REPOSITORY / "results/runs/test_activity/hill/analysis"))
        from eml4alk.mechanistic import run_reaction_flux_analysis as flux

        records = [dict(fit_id=fit, variant=variant, condition=condition.name,
                        reaction_id=reaction, integrated_absolute_net_activity=1.0)
                   for fit in ("a", "b") for variant in flux.VARIANTS
                   for condition in flux.CONDITIONS for reaction in (6, 7)]
        source = pd.DataFrame(records)
        fits = [SimpleNamespace(fit_id=fit) for fit in ("a", "b")]
        with patch.object(flux, "load_accepted_fits", return_value=fits):
            self.assertEqual(len(flux.validate_saved_activities(source, (6, 7))), 16)
            with self.assertRaisesRegex(ValueError, "complete supplied Hill ensemble"):
                flux.validate_saved_activities(source.iloc[:-1], (6, 7))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                flux.validate_saved_activities(pd.concat([source, source.iloc[:1]]), (6, 7))
            wrong_fits = source.replace({"fit_id": {"b": "unrelated"}})
            with self.assertRaisesRegex(ValueError, "complete supplied Hill ensemble"):
                flux.validate_saved_activities(wrong_fits, (6, 7))


if __name__ == "__main__":
    unittest.main()

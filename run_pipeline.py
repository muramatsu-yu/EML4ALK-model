#!/usr/bin/env python3
"""Command-line entry point for the EML4-ALK analysis."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "eml4alk-matplotlib")
)
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    from eml4alk.mechanistic.workflow import STAGES

    parser = argparse.ArgumentParser(
        description=(
            "Reproduce EML4-ALK Hill and mass-action analyses from accepted "
            "fits, or start the long parameter-estimation workflow."
        )
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="run the long differential-evolution fits before downstream analysis",
    )
    parser.add_argument(
        "--model",
        choices=("all", "hill", "mass_action"),
        default="all",
        help="limit execution to one model (default: both models)",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "manuscript", "prediction", "sensitivity", "plots", "mechanistic", "mechanistic-plots"),
        default="all",
        help="limit downstream work; mechanistic runs reaction activity; plots stages require an existing --run-id",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="configuration file (default: config.yaml beside this script)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help=("optional run identifier (default: YYYY-MM-DD_HH-MM-SS in Japan time); "
              "with --estimate, reuse it to resume saved seeds; required for --stage plots"),
    )
    parser.add_argument("--workers", type=int, default=1, help="independent fit workers (default: 1)")
    parser.add_argument("--mechanistic-from", default="dictionary",
                        choices=tuple(name for name, _ in STAGES),
                        help="resume reaction-activity analysis at a named stage")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and execute the selected pipeline stages."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.environ["EML4ALK_WORKERS"] = str(args.workers)
    os.environ["EML4ALK_MECHANISTIC_FROM"] = args.mechanistic_from
    from eml4alk.pipeline import PipelineError, run_pipeline

    try:
        run_pipeline(
            config_path=args.config,
            estimate=args.estimate,
            model_selection=args.model,
            stage=args.stage,
            run_id=args.run_id,
        )
    except (PipelineError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

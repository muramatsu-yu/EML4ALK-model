"""Independent per-fit reaction probes, retaining the original aggregation."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import contextlib
import importlib
import multiprocessing
import os
import sys
import pandas as pd


def calculate_fit(task):
    stage, fit, catalog, baseline = task
    module = importlib.import_module(f"{__package__}.{stage}")
    from .run_baseline_ensemble import load_model_equation

    equation, C, V = load_model_equation()
    function = (
        module.simulate_control_ensemble
        if stage == "run_reaction_control_analysis"
        else module.simulate_selected_reactions
    )
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        return function([fit], catalog, baseline, equation, C, V)


def main():
    stage = sys.argv[1]
    if stage not in {
        "run_reaction_control_analysis",
        "run_strong_reaction_inhibition_analysis",
    }:
        raise ValueError(stage)
    module = importlib.import_module(f"{__package__}.{stage}")
    strong = stage == "run_strong_reaction_inhibition_analysis"

    def parallel(fits, catalog, baseline, equation, C, V):
        tasks = [
            (stage, f, catalog, baseline[baseline.fit_id == f.fit_id].copy())
            for f in fits
        ]
        with ProcessPoolExecutor(
            max_workers=int(os.environ.get("EML4ALK_WORKERS", "1")),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            pieces = []
            for i, piece in enumerate(pool.map(calculate_fit, tasks), 1):
                pieces.append(piece)
                print(f"{stage}: {i}/{len(fits)} fits", flush=True)
        frames = [pd.concat([p[i] for p in pieces], ignore_index=True) for i in (0, 1)]
        if strong:
            trajectories = defaultdict(list)
            for piece in pieces:
                for k, v in piece[2].items():
                    trajectories[k].extend(v)
            return *frames, trajectories
        return tuple(frames)

    setattr(
        module,
        "simulate_selected_reactions" if strong else "simulate_control_ensemble",
        parallel,
    )
    sys.argv = [module.__file__]
    module.main()


if __name__ == "__main__":
    main()

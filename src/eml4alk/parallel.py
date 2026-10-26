"""Parallelize independent fits without changing ensemble-level selection."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os

import pandas as pd


def _fit_task(task):
    kind, engine_spec, fit, kwargs = task
    from .simulation import (
        simulate_dose_responses,
        simulate_pair_predictions,
        ModelAdapter,
        SimulationEngine,
    )

    name, settings, fixed_lor = engine_spec
    engine = SimulationEngine(
        ModelAdapter.load(name), settings, fixed_lor_concentration=fixed_lor
    )
    from .sensitivity import simulate_sensitivity
    from .mechanistic_analysis import simulate_ranked_fluxes

    functions = {
        "dose": simulate_dose_responses,
        "pairs": simulate_pair_predictions,
        "sensitivity": simulate_sensitivity,
        "flux": simulate_ranked_fluxes,
    }
    return functions[kind](engine=engine, fits=[fit], **kwargs)


def across_fits(kind, *, engine, fits, **kwargs):
    """Keep deterministic fit order; ranked fluxes receive the full-ensemble ranks."""
    workers = int(os.environ.get("EML4ALK_WORKERS", "1"))
    spec = (engine.model.name, engine.settings, engine.fixed_lor_concentration)
    tasks = [(kind, spec, fit, kwargs) for fit in fits]
    if workers == 1:
        pieces = [_fit_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pieces = []
            for i, piece in enumerate(pool.map(_fit_task, tasks), 1):
                pieces.append(piece)
                if i % 10 == 0 or i == len(tasks):
                    print(
                        f"[{engine.model.name}] {kind}: {i}/{len(tasks)} fits",
                        flush=True,
                    )
    if kind == "flux":
        # Each fit is evaluated against the same full-ensemble selected pairs.
        selected = pieces[0][1]
        for _, other in pieces[1:]:
            pd.testing.assert_frame_equal(selected, other)
        return pd.concat([p[0] for p in pieces], ignore_index=True), selected
    return pd.concat(pieces, ignore_index=True)

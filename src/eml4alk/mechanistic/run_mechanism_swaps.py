#!/usr/bin/env python3
"""Authorized within-fit three-block counterfactuals, without refitting.

All 2^3 combinations exchange V3 settings for V1 settings in recruitment (R),
condensate suppression (C), and the extra ERBB pool (E). The complete cube also
contains the reciprocal V1-to-V3 comparisons. Both previously analysed contexts
are retained. Source equations and fitted files are never modified.
"""

from .paths import REPOSITORY, OUTPUTS, REFERENCE_FITS, DYNAMICS_TOLERANCE
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy
from scipy.integrate import solve_ivp

from .run_baseline_ensemble import (
    apply_context,
    load_accepted_fits,
    load_model_equation,
    CONDITIONS,
)
from .model_access import MODEL_DIR

ROOT = REPOSITORY
OUT = OUTPUTS / "mechanism_swaps"
from .paths import ANALYSIS

CHECKPOINTS = ANALYSIS / "checkpoints/mechanism_swaps"
TIMES = np.arange(1801, dtype=float)
BACKGROUND = ("untreated", "alk_inhibition_80")
BLOCKS = {
    1: "R: ALK recruitment",
    2: "C: condensate suppression",
    4: "E: extra ERBB2/3 pool",
}
CONTROL_REACTIONS = (12, 15, 20, 23, 32, 39, 42, 44)
FLUX_REACTIONS = (5, 14, 22, 30, 39, 40, 42, 43, 44, 45)
OBSERVABLES = ("aPI3K", "PIP3", "pAKT", "pERK", "total_pALK", "PI3K", "Shc")
RTOL = min(DYNAMICS_TOLERANCE, 1e-6)
ATOL = min(DYNAMICS_TOLERANCE, 1e-8)


def fingerprint():
    from .paths import CONFIG_PATH

    paths = [
        CONFIG_PATH,
        Path(__file__).with_name("paths.py"),
        Path(__file__),
        Path(__file__).with_name("run_baseline_ensemble.py"),
        Path(__file__).with_name("model_access.py"),
        *sorted(MODEL_DIR.rglob("*.py")),
        *sorted(REFERENCE_FITS.glob("*.npz")),
        REFERENCE_FITS / "manifest.csv",
    ]
    hashes = {
        str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    return hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest(), hashes


def settings(fit, condition, mask, C, V):
    x, y = apply_context(fit.parameters, fit.initial_values, "V3", condition, C, V)
    if mask & 1:
        x[C.k20_V3] = fit.parameters[C.k20_V1] * condition.alk_activity
        x[C.k23_V3] = fit.parameters[C.k23_V1] * condition.alk_activity
    if mask & 2:
        x[C.K_COND_V3] = fit.parameters[C.K_COND_V1]
        x[C.n_COND_V3] = fit.parameters[C.n_COND_V1]
    if mask & 4:
        y[V.ErbB2_3] = fit.initial_values[V.ErbB2_3]
    return x, y


def observe(states, V):
    total = (
        states[V.pALK]
        + states[V.pALK_PI3K]
        + states[V.pALK_aPI3K]
        + states[V.pALK_Shc]
        + states[V.pALK_pShc]
    )
    return np.vstack(
        [
            states[V.aPI3K],
            states[V.PIP3],
            states[V.pAKT],
            states[V.pERK],
            total,
            states[V.PI3K],
            states[V.Shc],
        ]
    )


def checked_solve(fun, y0, args=(), rtol=RTOL, atol=ATOL):
    sol = solve_ivp(
        fun,
        (0.0, 1800.0),
        y0,
        args=args,
        method="BDF",
        t_eval=TIMES,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success or not np.isfinite(sol.y).all() or sol.y.shape[1] != len(TIMES):
        raise RuntimeError(f"Invalid ODE solution: {sol.message}")
    if sol.y[:42].min() < -1e-6:
        raise RuntimeError(
            f"State below numerical negativity tolerance: {sol.y[:42].min()}"
        )
    return sol


def solve_baseline(eq, x, y0, V, rtol=RTOL, atol=ATOL):
    # Integrate signed and absolute rates as auxiliary observables. This avoids
    # treating 1-second trapezoidal flux quadrature as exact mass balance.
    def rhs(t, z):
        y = z[: V.NUM]
        v = eq.flux(t, y, x)
        selected = np.array([v[r] for r in FLUX_REACTIONS])
        return np.r_[eq.diffeq(t, y, *x), selected, np.abs(selected)]

    sol = checked_solve(
        rhs, np.r_[y0, np.zeros(2 * len(FLUX_REACTIONS))], rtol=rtol, atol=atol
    )
    states = sol.y[: V.NUM]
    all_flux = [eq.flux(t, states[:, i], x) for i, t in enumerate(TIMES)]
    f = np.array([[v[r] for r in FLUX_REACTIONS] for v in all_flux]).T
    # Full stoichiometric closure for the tracked pools, using signed rates.
    q = dict(zip(FLUX_REACTIONS, sol.y[V.NUM : V.NUM + len(FLUX_REACTIONS), -1]))
    balances = {
        "aPI3K": q[5] + q[14] + q[22] - q[30],
        "PIP3": q[42] - q[43],
        "pAKT": q[44] - q[45],
        "pERK": q[39] - q[40],
    }
    errors = {
        k: float(integral - (states[getattr(V, k), -1] - y0[getattr(V, k)]))
        for k, integral in balances.items()
    }
    maxerr = max(abs(a) for a in errors.values())
    if maxerr > 1e-6:
        raise RuntimeError(f"Pool balance fails: {errors}")
    for a, b in [(V.PI, V.PIP3), (V.AKT, V.pAKT), (V.ERK, V.pERK)]:
        np.testing.assert_allclose(
            states[a] + states[b], y0[a] + y0[b], atol=1e-6, rtol=1e-8
        )
    return sol, observe(states, V), f, errors


def worker(task):
    index, condition_name, expected_hash = task
    fit = load_accepted_fits(None)[index]
    path = CHECKPOINTS / f"{fit.fit_id}_{condition_name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if str(d["fingerprint"].item()) == expected_hash:
                return str(path), True
        raise RuntimeError(f"Stale checkpoint must be preserved separately: {path}")
    start = time.monotonic()
    equation, C, V = load_model_equation()
    condition = next(c for c in CONDITIONS if c.name == condition_name)
    trajectories = np.empty((8, len(OBSERVABLES), len(TIMES)))
    flux_traces = np.empty((8, len(FLUX_REACTIONS), len(TIMES)))
    integrated = np.empty((8, 2, len(FLUX_REACTIONS)))
    control_means = np.empty((8, len(CONTROL_REACTIONS), len(OBSERVABLES)))
    xs = np.empty((8, len(fit.parameters)))
    ys = np.empty((8, V.NUM))
    diagnostics = []
    balance_errors = []
    baseline_identity = 0.0
    for mask in range(8):
        x, y0 = settings(fit, condition, mask, C, V)
        xs[mask] = x
        ys[mask] = y0
        eq = equation({})
        sol, obs, f, err = solve_baseline(eq, x, y0, V)
        trajectories[mask] = obs
        flux_traces[mask] = f
        integrated[mask] = sol.y[V.NUM :, -1].reshape(2, len(FLUX_REACTIONS))
        balance_errors.append(list(err.values()))
        diagnostics.append([mask, 0, sol.nfev, sol.njev, float(sol.y[: V.NUM].min())])
        if mask in (0, 7):
            variant = "V3" if mask == 0 else "V1"
            xr, yr = apply_context(
                fit.parameters, fit.initial_values, variant, condition, C, V
            )
            np.testing.assert_array_equal(y0, yr)
            # All kinetic RHS values must agree along the actual trajectory.
            for k in (0, 1, 10, 100, 600, 1800):
                a = np.asarray(eq.diffeq(TIMES[k], sol.y[: V.NUM, k], *x))
                b = np.asarray(eq.diffeq(TIMES[k], sol.y[: V.NUM, k], *xr))
                baseline_identity = max(baseline_identity, float(np.max(np.abs(a - b))))
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        for j, rid in enumerate(CONTROL_REACTIONS):
            pert = checked_solve(equation({rid: 0.9}).diffeq, y0, args=tuple(x))
            control_means[mask, j] = observe(pert.y, V).mean(axis=1)
            diagnostics.append([mask, rid, pert.nfev, pert.njev, float(pert.y.min())])
    if (trajectories[:, :, 1:].mean(axis=2) <= 0).any():
        raise RuntimeError("Nonpositive baseline means prevent logarithmic comparison")
    # Persist actual parameter and initial-state vectors for every hybrid.
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        fingerprint=expected_hash,
        fit_id=fit.fit_id,
        condition=condition_name,
        trajectories=trajectories,
        flux_traces=flux_traces,
        integrated_flux=integrated,
        control_means=control_means,
        parameters=xs,
        initial_values=ys,
        diagnostics=np.asarray(diagnostics),
        balance_errors=np.asarray(balance_errors),
        identity_rhs_max_abs=baseline_identity,
        elapsed_seconds=time.monotonic() - start,
    )
    tmp.replace(path)
    return str(path), False


def collect(expected_hash, input_hashes):
    rows = []
    controls = []
    balances = []
    diags = []
    parameters = []
    _, C, V = load_model_equation()
    for fit in load_accepted_fits(None):
        for condition in BACKGROUND:
            path = CHECKPOINTS / f"{fit.fit_id}_{condition}.npz"
            with np.load(path, allow_pickle=False) as d:
                assert str(d["fingerprint"].item()) == expected_hash
                means = d["trajectories"].mean(axis=2)
                for mask in range(8):
                    common = dict(
                        fit_id=fit.fit_id, condition=condition, swap_mask=mask
                    )
                    row = dict(
                        common,
                        **{
                            f"mean_{k}": means[mask, i]
                            for i, k in enumerate(OBSERVABLES)
                        },
                    )
                    row.update(
                        {
                            f"final_{k}": d["trajectories"][mask, i, -1]
                            for i, k in enumerate(OBSERVABLES)
                        }
                    )
                    # Raw existing score only; do not redefine an untreated
                    # denominator independently for each counterfactual.
                    row["linear_score"] = (
                        1
                        + fit.b_pakt * row["mean_pAKT"]
                        + fit.c_perk * row["mean_pERK"]
                    )
                    rows.append(row)
                    for j, rid in enumerate(FLUX_REACTIONS):
                        balances.append(
                            dict(
                                common,
                                reaction_id=rid,
                                integrated_net_rate=d["integrated_flux"][mask, 0, j],
                                integrated_absolute_rate=d["integrated_flux"][
                                    mask, 1, j
                                ],
                            )
                        )
                    for j, rid in enumerate(CONTROL_REACTIONS):
                        cr = dict(common, reaction_id=rid)
                        for obs in ("pAKT", "pERK"):
                            oi = OBSERVABLES.index(obs)
                            cr[f"control_{obs}"] = np.log(
                                d["control_means"][mask, j, oi] / means[mask, oi]
                            ) / np.log(0.9)
                            cr[f"perturbed_mean_{obs}"] = d["control_means"][
                                mask, j, oi
                            ]
                        controls.append(cr)
                    x = d["parameters"][mask]
                    y = d["initial_values"][mask]
                    parameters.append(
                        dict(
                            common,
                            k20_effective=x[C.k20_V1] + x[C.k20_V3],
                            k23_effective=x[C.k23_V1] + x[C.k23_V3],
                            K_cond_effective=x[C.K_COND_V1] + x[C.K_COND_V3],
                            n_cond_effective=x[C.n_COND_V1] + x[C.n_COND_V3],
                            initial_ErbB2_3=y[V.ErbB2_3],
                        )
                    )
                for mask, rid, nfev, njev, minstate in d["diagnostics"]:
                    diags.append(
                        dict(
                            fit_id=fit.fit_id,
                            condition=condition,
                            swap_mask=int(mask),
                            reaction_id=int(rid),
                            nfev=int(nfev),
                            njev=int(njev),
                            minimum_state=minstate,
                            maximum_balance_error=float(
                                np.max(np.abs(d["balance_errors"]))
                            ),
                            baseline_identity_rhs_max_abs=float(
                                d["identity_rhs_max_abs"]
                            ),
                        )
                    )
    for name, data in [
        ("counterfactual_signals", rows),
        ("counterfactual_controls", controls),
        ("counterfactual_flux_integrals", balances),
        ("solver_diagnostics", diags),
        ("effective_swap_settings", parameters),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)
    assert (
        len(rows) == 42 * 2 * 8
        and len(controls) == 42 * 2 * 8 * 8
        and len(diags) == 42 * 2 * 8 * 9
    )
    manifest = dict(
        fingerprint=expected_hash,
        input_sha256=input_hashes,
        accepted_fits=42,
        contexts=list(BACKGROUND),
        n_hybrids_per_fit_context=8,
        blocks=BLOCKS,
        mask_semantics="set bit means replace that V3 block with its paired V1 setting",
        control_reactions=CONTROL_REACTIONS,
        control_remaining_rate=0.9,
        rtol=RTOL,
        atol=ATOL,
        time_seconds=[0, 1800],
        sample_step_seconds=1,
        n_ode_solves=len(diags),
        baseline_solves=len(rows),
        reaction_probe_solves=len(controls),
        refitting=False,
        integrated_flux_method="ODE auxiliary states, both signed and absolute integrals",
        solver="scipy.integrate.solve_ivp BDF",
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
    )
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"COMPLETE: {len(rows)} baselines; {len(controls)} control probes; {len(diags)} successful ODE solves",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    digest, hashes = fingerprint()
    tasks = [
        (i, c, digest) for i in range(len(load_accepted_fits(None))) for c in BACKGROUND
    ]
    if args.benchmark:
        start = time.monotonic()
        print(worker(tasks[0]), "seconds", time.monotonic() - start, flush=True)
        return
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        future = {pool.submit(worker, t): t for t in tasks}
        for n, f in enumerate(as_completed(future), 1):
            path, cached = f.result()
            print(
                f"{n}/{len(tasks)} fit-context cubes complete; cached={cached}; elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
    collect(digest, hashes)


if __name__ == "__main__":
    main()

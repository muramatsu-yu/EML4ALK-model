#!/usr/bin/env python3
"""Independent unaugmented, stricter-solver check of selected complete cubes."""

import json
import numpy as np
import pandas as pd
from .run_mechanism_swaps import (
    OUT,
    BACKGROUND,
    OBSERVABLES,
    CONDITIONS,
    settings,
    observe,
    checked_solve,
    load_accepted_fits,
    load_model_equation,
)


def main():
    s = pd.read_csv(OUT / "counterfactual_signals.csv")
    c = pd.read_csv(OUT / "counterfactual_controls.csv")
    p = s[s.condition.eq("untreated")].pivot(
        index="fit_id", columns="swap_mask", values="mean_pAKT"
    )
    gap = np.log2(p[0] / p[7])
    retained = np.log2(p[1] / p[7]).abs()
    selected = list(
        dict.fromkeys(
            [sorted(p.index)[0], gap.idxmin(), gap.idxmax(), retained.idxmax()]
        )
    )
    # Keep four distinct cases even if two selection rules pick the same fit.
    for fit in retained.sort_values(ascending=False).index:
        if len(selected) >= 4:
            break
        if fit not in selected:
            selected.append(fit)
    fits = {f.fit_id: f for f in load_accepted_fits(None)}
    equation, C, V = load_model_equation()
    rows = []
    n_solves = 0
    for fit_id in selected:
        fit = fits[fit_id]
        for name in BACKGROUND:
            condition = next(v for v in CONDITIONS if v.name == name)
            for mask in range(8):
                x, y = settings(fit, condition, mask, C, V)
                sol = checked_solve(
                    equation({}).diffeq, y, args=tuple(x), rtol=1e-8, atol=1e-10
                )
                n_solves += 1
                means = observe(sol.y, V).mean(axis=1)
                old = s[
                    s.fit_id.eq(fit_id) & s.condition.eq(name) & s.swap_mask.eq(mask)
                ].iloc[0]
                for obs in ("pAKT", "pERK"):
                    value = means[OBSERVABLES.index(obs)]
                    rows.append(
                        dict(
                            fit_id=fit_id,
                            condition=name,
                            swap_mask=mask,
                            metric=f"signal_{obs}",
                            primary=old[f"mean_{obs}"],
                            strict=value,
                            difference=value - old[f"mean_{obs}"],
                            relative_difference=value / old[f"mean_{obs}"] - 1,
                        )
                    )
                for rid in (20, 23):
                    pert = checked_solve(
                        equation({rid: 0.9}).diffeq,
                        y,
                        args=tuple(x),
                        rtol=1e-8,
                        atol=1e-10,
                    )
                    n_solves += 1
                    pm = observe(pert.y, V).mean(axis=1)
                    oldc = c[
                        c.fit_id.eq(fit_id)
                        & c.condition.eq(name)
                        & c.swap_mask.eq(mask)
                        & c.reaction_id.eq(rid)
                    ].iloc[0]
                    for obs in ("pAKT", "pERK"):
                        i = OBSERVABLES.index(obs)
                        value = np.log(pm[i] / means[i]) / np.log(0.9)
                        rows.append(
                            dict(
                                fit_id=fit_id,
                                condition=name,
                                swap_mask=mask,
                                metric=f"control_R{rid}_{obs}",
                                primary=oldc[f"control_{obs}"],
                                strict=value,
                                difference=value - oldc[f"control_{obs}"],
                                relative_difference=np.nan,
                            )
                        )
        print("Stricter solver checked:", fit_id, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "strict_validation_by_fit.csv", index=False)
    signal = d[d.metric.str.startswith("signal")]
    control = d[d.metric.str.startswith("control")]
    gapdiff = []
    switches = 0
    for (fit, name, metric), g in signal.groupby(["fit_id", "condition", "metric"]):
        g = g.set_index("swap_mask")
        old = np.log2(g.primary / g.loc[7, "primary"])
        new = np.log2(g.strict / g.loc[7, "strict"])
        gapdiff.extend((new - old).abs().tolist())
        switches += int(
            ((old.abs() <= np.log2(1.01)) != (new.abs() <= np.log2(1.01))).sum()
        )
    result = dict(
        selected_fit_ids=selected,
        selection="first seed; smallest/largest untreated pAKT contrast; largest recruitment-only residual",
        n_additional_ode_solves=n_solves,
        solver="unaugmented original RHS, BDF",
        rtol=1e-8,
        atol=1e-10,
        maximum_signal_relative_difference=float(
            signal.relative_difference.abs().max()
        ),
        maximum_absolute_control_difference=float(control.difference.abs().max()),
        maximum_absolute_log2_gap_difference=float(max(gapdiff)),
        n_one_percent_signal_closure_classification_changes=switches,
    )
    assert result["maximum_signal_relative_difference"] < 0.001
    assert result["maximum_absolute_control_difference"] < 0.01
    (OUT / "strict_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

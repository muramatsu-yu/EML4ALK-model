"""Regenerate additional figures from saved tables and mechanism checkpoints."""

import pandas as pd
from .paths import OUTPUTS

READ = lambda rel: pd.read_csv(OUTPUTS / rel)


def baseline():
    from . import run_baseline_ensemble as m

    d = READ("baseline_ensemble/fit_level_trajectories.csv.gz")
    # Saved table order: fit, variant, condition, time, with observable columns.
    n = d.fit_id.nunique()
    nt = len(m.TIME_SECONDS)
    assert len(d) == n * 2 * 6 * nt
    values = (
        d[list(m.OBSERVABLES)]
        .to_numpy()
        .reshape(n, 2, 6, nt, 4)
        .transpose(0, 1, 2, 4, 3)
    )
    m.plot_trajectories(values, OUTPUTS / "baseline_ensemble")
    m.plot_viability(
        READ("baseline_ensemble/viability_summary.csv"), OUTPUTS / "baseline_ensemble"
    )


def flux():
    from . import run_reaction_flux_analysis as m

    folder = OUTPUTS / "reaction_flux"
    cat = READ("model_dictionary/reaction_catalog.csv")
    get = lambda f: pd.read_csv(folder / f)
    m.plot_selected_reactions(
        get("integrated_reaction_flux_by_fit.csv.gz"),
        get("integrated_reaction_flux_summary.csv"),
        get("paired_v3_minus_v1_integrated_flux.csv"),
        get("paired_v3_minus_v1_integrated_flux_summary.csv"),
        cat,
        folder,
    )
    m.plot_matched_activity_changes(
        get("matched_background_flux_changes_by_fit.csv"),
        get("matched_background_flux_changes_summary.csv"),
        cat,
        folder,
    )


def control():
    from . import run_reaction_control_analysis as m

    folder = OUTPUTS / "reaction_control"
    cat = m.active_reaction_catalog(READ("model_dictionary/reaction_catalog.csv"))
    get = lambda f: pd.read_csv(folder / f)
    m.plot_signalling_control_heatmap(
        get("signalling_control_summary.csv"), cat, folder
    )
    m.plot_paired_control_heatmap(
        get("paired_v3_minus_v1_control_summary.csv"), cat, folder
    )
    m.plot_viability_decomposition_heatmap(
        get("viability_control_summary.csv"), cat, folder
    )
    m.plot_traffic_vs_control(get("traffic_control_comparison.csv"), folder)


def strong():
    from . import run_strong_reaction_inhibition_analysis as m

    folder = OUTPUTS / "strong_reaction_inhibition"
    cat = m.selected_reaction_catalog(READ("model_dictionary/reaction_catalog.csv"))
    s = READ("strong_reaction_inhibition/strong_signalling_summary.csv")
    m.plot_strong_response_heatmap(s, cat, folder)
    m.plot_local_vs_strong(s, folder)
    m.plot_nonlinearity_heatmap(s, cat, folder)
    m.plot_paired_response_heatmap(
        READ("strong_reaction_inhibition/paired_v3_minus_v1_strong_summary.csv"),
        cat,
        folder,
    )
    m.plot_viability_heatmap(
        READ("strong_reaction_inhibition/strong_viability_summary.csv"), cat, folder
    )


def parameters():
    from . import run_parameter_association_analysis as m

    folder = OUTPUTS / "parameter_association"
    a = READ("parameter_association/parameter_metric_associations.csv.gz")
    cat = READ("parameter_association/fitted_variable_catalog.csv")
    compact = m.build_compact_summary_tables(a)
    for fn in [
        m.plot_family_overview,
        m.plot_paired_traffic,
        m.plot_paired_control,
        m.plot_paired_viability,
    ]:
        fn(a, cat, folder)
    m.plot_magnitude_stability(a, folder)
    m.plot_robust_paired_associations(compact["paired"], folder)
    m.plot_robust_direct_associations(compact["direct"], folder)
    m.plot_initial_condition_recurrence(
        compact["initial"], compact["initial_summary"], folder
    )
    m.plot_covariance_warnings(compact["unused"], folder)


def sankey():
    from . import build_reaction_flux_sankey as m

    folder = OUTPUTS / "reaction_flux_sankey"
    for c in m.CONDITIONS:
        m.plot_focused_comparison(
            READ("reaction_flux_sankey/focused_sankey_reactions.csv"),
            READ("reaction_flux_sankey/viability_readout_summary.csv"),
            c,
            folder,
        )
    # Full HTML already specifies Arial; its SVG labels inherit this family.
    from . import build_focused_sankey_publication as f

    f.main()
    from . import build_differential_activity_map as d

    d.main()


def recent():
    from . import analyze_mechanism_swaps as m

    m.baseline_balance(
        READ("mechanism_swaps/counterfactual_signals.csv"),
        READ("mechanism_swaps/counterfactual_flux_integrals.csv"),
    )
    m.trajectories()
    m.swap_figures(
        READ("mechanism_swaps/counterfactual_contrasts_by_fit.csv"),
        READ("mechanism_swaps/mechanism_attributions_by_fit.csv"),
    )
    from . import analyze_activity_control_consistency as a

    joined = READ("mechanistic_consistency/activity_control_by_fit.csv.gz")
    patterns = READ("mechanistic_consistency/variant_patterns_by_fit.csv")
    joint = READ("mechanistic_consistency/joint_variant_patterns_by_fit.csv")
    for c in a.CONDITIONS:
        a.compare_plot(joined, c)
    a.pattern_plot(
        patterns,
        sorted(patterns.fit_id.unique()),
        joint[["fit_id", "final_rmse"]].drop_duplicates(),
    )
    a.paired_activity_control_plot(patterns)
    a.context_control_plot(joined)
    a.rmse_plot(patterns, joint)
    from . import plot_variant_activity_ratios as v

    v.main()


def main():
    for function in (baseline, flux, control, strong, parameters, sankey, recent):
        print("Redrawing", function.__name__, flush=True)
        function()
    from . import build_reaction_flux_sankey

    build_reaction_flux_sankey.main()


if __name__ == "__main__":
    main()

# Manuscript figures

The default run produces 29 panels per model under
`results/runs/<run_id>/<model>/analysis/figures/`. The table lists the file
numbers used in both the `hill` and `mass_action` folders. Figure 1A–C and
Tables S1–S4 are prepared separately.

| Figure | Content |
| --- | --- |
| 2A–B | Dose responses for single agents (A) and AKT VIII with and without HRG (B) |
| 3A–B | Reaction fluxes without treatment (A) and with 80% ALK inhibition (B) |
| 4A–B | V1 versus V3 protein concentration integrals (A) and weighted pAKT/pERK ratios after V3-to-V1 substitutions (B) |
| 5A–C | Mean target-pair ranks (A), V3 − V1 rank differences (B), and per-fit ranks of the top ten pairs (C) at 10%, 50%, and 80% inhibition |
| 6A–B | Per-fit ranks at 50% inhibition for V1 (A) and V3 (B) |
| 7A–B | Pathway-pair preference across inhibition levels (A) and single- and second-target effects (B) |
| 8A–B | Viability sensitivity to model parameters (A) and initial concentrations (B) |
| S1A–B | Full dose-response fits for V1 (A) and V3 (B) |
| S2A–D | Fitted model parameters (A), initial concentrations (B), inhibition constants (C), and viability parameters (D) |
| S3 | pALK, pERK, and pAKT time courses |
| S4A–B, S5A–B | Per-fit ranks for V1 (A) and V3 (B) at 80% (S4) and 10% (S5) inhibition |
| S6, S7, S8 | Flux changes for top-ranked pairs at 50% (S6), 80% (S7), and 10% (S8) inhibition |

| Mass-action output | Number in the manuscript |
| --- | --- |
| FigureS1A, FigureS1B | S9A, S9B |
| Figure5A, Figure5B, Figure5C | S10A, S10B, S10C |

Generate the tables and figures in a new run using the environment described
in the root README.

```bash
python run_pipeline.py --run-id paper_figures
```

To redraw from this run's saved tables, use
`python run_pipeline.py --stage plots --run-id paper_figures`.

ERK/AKT pathway comparisons are implemented in `pathway_analysis.py` and
`pathway_plotting.py` under `src/eml4alk/`. `--stage pathway` calculates
their four numerical tables for each selected model and saves the fitted
parameters. `--stage plots` renders the figures. These tables are also
included in `all` and `prediction` when using the supplied fits.

The comparisons use the 42 accepted Hill fits or 43 accepted mass-action fits,
with no HRG or background ALK inhibition,
and the arithmetic mean of 1,801 signal samples over 0–1,800 s.
BDF relative and absolute tolerances are both 1e-4. ERK-pathway targets are pShc_GS, Ras_GTP,
aRaf, pMEK and pERK; AKT-pathway targets are aPI3K, PIP3 and pAKT.

- **Figure 7A** uses `pair_preference` to show the minimum predicted viability among the 15 ERK–AKT (EA) pairs
  minus the minimum among the 10 ERK–ERK (EE) pairs, at 5–95% per-target inhibition in 5%
  steps. Each line is one fit. Both variants highlight seeds 7, 16 and 14 in
  the Hill model and seeds 6, 16 and 14 in the mass-action model.
- **Figure 7B** uses `target_effects` to show weighted signal loss relative to the untreated weighted signal
  total, at 10%, 50% and 80% inhibition. The weighted signal is
  `a * mean(pAKT) + e * mean(pERK)`, using the fitted viability coefficients `a`
  and `e`. The upper row selects the best single target within each pathway.
  The lower row fixes the best ERK single
  target within each fit and strength, then subtracts its effect from the best
  simultaneous pair containing it. Points and connecting lines show medians;
  shaded bands show interquartile ranges across the model's accepted fits. Both targets are
  inhibited simultaneously.
- **Figure 4B** uses `variant_signal_ratios` to show untreated, viability-coefficient-weighted pAKT/pERK ratios
  before and after independent V3-to-V1 substitutions of k20, k23, or all
  variant-specific settings. The all-settings comparison includes k20, k23 and
  the ErbB2/3 increment in both models, plus K_COND in the Hill model.

`pair_preference.csv`, `target_effects.csv`, `target_effects_summary.csv`
and `variant_signal_ratios.csv` are the saved inputs for these plots. The effect
table retains the selected target identities and individual effects; the
variant table contains only the four untreated settings used in the figure.
The figures use Arial and a width of 180 mm. Pair preference and target effects
are 102 mm high; variant signal ratios are 57 mm high. PNG resolutions are
350, 360 and 350 dpi, respectively. The default configuration also writes
these three panels as PDF and SVG files in each model's figure directory.

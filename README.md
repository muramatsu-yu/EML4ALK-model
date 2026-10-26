# EML4-ALK signalling-model analysis

Code, models and experimental data for the EML4-ALK V1 and V3 analyses.
Two ODE models are included: `hill` (the main model) and `mass_action`
(the comparison model). The default workflow uses the supplied parameter fits
and preprocessed experimental data to recalculate analyses and generate figures.

## Installation

Run these commands from the directory containing this README and `run_pipeline.py`:

```bash
conda env create -f environment.yml
conda activate eml4alk-paper
```

The supplied [environment file](environment.yml) specifies Linux x86_64 packages
and builds. On Windows, use WSL. Install Arial and make it available to Matplotlib
before generating figures. The environment includes `pypdf` for strict PDF
validation; update an existing environment with `conda env update -f environment.yml`.

Run all commands below from the same directory with this environment active.

## Run the analysis

```bash
python run_pipeline.py
```

This runs the existing manuscript analyses for both models and the reaction-activity
analysis for the Hill model, using the accepted fits and matching
[preprocessed experimental data](results/reference/processed_training_data.csv)
in `results/reference/`. It recalculates simulations and sensitivity analyses
and exports numerical tables and figures; parameter estimation is not repeated.
See the [provisional reproducibility notes](#reproducibility-notes-provisional)
for the preprocessing comparison currently under review.

To select one model and name its output directory:

```bash
python run_pipeline.py --model hill --run-id hill_analysis
python run_pipeline.py --model mass_action --run-id mass_action_analysis
```

Outputs are saved under `results/runs/<run_id>/`, with numerical CSV files in
`<model>/analysis/tables/` and PNG, PDF and SVG figures in
`<model>/analysis/figures/`.
Without `--run-id`, a new directory is named using Japan time. Reusing an explicit
run ID can overwrite analysis outputs; choose a new name to retain earlier results.

Settings are in [config.yaml](config.yaml). To select another configuration:

```bash
python run_pipeline.py --config path/to/config.yaml
```

Relative data and results paths are resolved from the configuration file's directory.
Use `--stage prediction` or `--stage sensitivity` for the corresponding numerical
outputs without figures. Run `python run_pipeline.py --help` for all options.

## Redraw figures

```bash
python run_pipeline.py --stage plots --run-id existing_run
```

Replace `existing_run` with a completed analysis directory under `results/runs/`.
This overwrites its figures using saved tables and the original fit archives;
only baseline time courses are recalculated. Add `--model hill` or
`--model mass_action` to redraw one model.

Use this for styling changes while keeping the analysis settings unchanged.
Changes to models, parameters or numerical settings require a new analysis run.
Saved tables for all three pair-inhibition strengths and sensitivity are required;
older runs missing these tables need a full analysis first. This stage requires
`--run-id` and cannot be combined with `--estimate`.

## Re-estimate parameters

To preprocess the [raw measurements](data/viability_data.csv), estimate new
parameters and run the downstream analysis:

```bash
python run_pipeline.py --estimate --stage manuscript --run-id new_fits
```

Add `--model hill` or `--model mass_action` to estimate one model. Estimation can
take substantial time. Seeds 1–50 are used by default; adjust `estimation.seed_start`,
`estimation.seed_end` and `estimation.workers` in `config.yaml` as needed
(`workers: -1` uses all available CPUs). Repeating the command with the same run ID
resumes saved seeds; keep the inputs and estimation settings unchanged when resuming.

Each seed saves an NPZ parameter archive, and `manifest.csv` records fit quality.
With the supplied configuration, fits with RMSE ≤ 14 are used downstream.

## Reproducibility notes (provisional)

> **DRAFT — these observations are recorded for discussion. The interpretation
> and final wording will be reviewed before public release.**

The supplied preprocessing table was used for the original parameter estimation.
In the author's recent check on the original compute cluster, the maximum absolute
change in target viability was approximately 9.3 × 10⁻¹³ percentage points.

The author also checked preprocessing locally under WSL using an environment
created from the supplied environment file. Relative to the supplied table, the
maximum target difference was 3.793 percentage points. Across the 340
positive-concentration training conditions, the RMSE between the two sets of
targets was 0.4119 percentage points.

Using the same saved predictions from the 42 accepted Hill parameter sets, RMSE
increased by 0.0173–0.0646 (mean 0.0414) when evaluated against the locally
reprocessed targets. Nine sets crossed the threshold of 14 in this comparison.
Parameters were not re-estimated, and the original fits and acceptance decisions
have not been changed. The cause of the preprocessing difference remains unresolved.

The integration check on this WSL machine on 2026-10-16 reproduced the supplied
targets exactly when CSV values were read with round-trip precision. It did not
reproduce the discrepancy above; this does not establish why the earlier local
check differed. Numerical validation reports the preprocessing comparison for each checked run;
the supplied training targets and fit acceptance remain unchanged.

Default runs reuse the supplied preprocessing table and corresponding fits;
`--estimate` repeats preprocessing from raw data. See [data/README.md](data/README.md)
for the input format and preprocessing procedure.

## Reaction-activity maps

The added analysis uses the supplied **42 accepted Hill fits** and produces two
maps: untreated (**Figure 3A**) and 80% virtual ALK inhibition (**Figure 3B**).
Model equations, parameters, existing manuscript analyses and figure numbering
are unchanged. Main Figures 4–5 still use 50% combination inhibition; 80% and 10%
combination inhibition remain supplementary. The fixed 80% ALK background in
Figure 3B is a separate condition.

```bash
# Existing manuscript analyses plus reaction-activity maps (default).
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_pipeline.py --workers 8 --run-id full_analysis
# Existing manuscript analyses only, for both models.
python run_pipeline.py --stage manuscript --model all --workers 8 --run-id manuscript_only
# Only the reaction-activity calculation and its two maps.
python run_pipeline.py --stage mechanistic --model hill --workers 8 --run-id reaction_activity
```

The reaction-activity workflow has three stages: `dictionary`, `activity`, and
`differential-activity`. Independent fits run in separate processes. It writes
an existing-reaction catalogue, integrated net-rate activities and solver
diagnostics, then derives the paired tables and draws the two maps. It generates
no separate Sankey, distribution, local-control, strong-inhibition, fitted-variable
association or mechanism-swap analysis. The shared focused-network drawing helpers
remain in the code because the adopted maps use them.

Fresh calculation evaluates the 45 existing reactions, for V1 and V3 in the two
conditions, over 0–1800 seconds at one-second sampling with BDF and the configured
dynamics tolerance (currently relative and absolute tolerances of 1e-6).
The maps select 24 reactions, including the existing R6–R8 and R15–R17 ERBB–Shc
routes. No model reactions are added. The paired table has **2016 rows**
(42 fits × 2 conditions × 24 reactions); its summary has **48 rows**.

Newly estimated ensembles are not supported by this reaction-activity workflow.
Use `--estimate --stage manuscript` for new estimation. Attaching reaction-activity
analysis to a run containing estimated archives or mismatched saved parameters
raises an error rather than loading a different ensemble.

To resume calculation with unchanged inputs and settings:

```bash
python run_pipeline.py --stage mechanistic --model hill --run-id reaction_activity --mechanistic-from activity --workers 8
```

### Redraw from saved activities

```bash
python run_pipeline.py --stage mechanistic-plots --model hill --run-id reaction_activity
```

This requires only
`results/runs/reaction_activity/hill/analysis/tables/reaction_flux/integrated_reaction_flux_by_fit.csv.gz`.
It regenerates the paired tables and both maps without solving ODEs or refitting.
The files are exported into `hill/analysis/figures/differential_activity/`:

- `Figure3A_reaction_activity_untreated.{png,pdf,svg}`
- `Figure3B_reaction_activity_alk_inhibition_80.{png,pdf,svg}`

To redraw from the adopted reference tables in a new working run:

```bash
mkdir -p results/runs/reference_redraw/hill/analysis/tables
cp -r results/reference/hill/tables/reaction_flux results/runs/reference_redraw/hill/analysis/tables/
python run_pipeline.py --stage mechanistic-plots --model hill --run-id reference_redraw
```

Both workflows use Arial and the common publication exporter. Arial is discovered
from installed fonts, `EML4ALK_ARIAL_DIR`, or Windows Fonts under WSL. Reaction-map
colours and the drug-response variant-difference heatmaps use the same shared
`coolwarm` definition. Combination labels use the shared pathway colours for each
protein individually; separators and annotations retain their normal colour.

### Figure caption and interpretation

**Figure 3. Reaction activity in EML4-ALK V1 and V3.** (A) Untreated.
(B) 80% virtual ALK inhibition. For reaction r and fit i, activity A is the
0–30 minute integral of the absolute **net** reaction rate. Ribbon width is
proportional to the square root of the median of the 84 activities from both
variants, with no minimum-width floor. Colour is
`log2(median_i(A_V3_i / A_V1_i))`; each printed reaction label gives that median
paired V3/V1 ratio. Both conditions use the same width and colour scales.
There is no pseudocount. The maps display selected signalling routes, including
ERBB1 and ERBB2/3 binding and phosphorylation of Shc before the shared GS input.
Activity is not conserved material flow, output control or statistical significance.
The paired values and interquartile summaries are retained in the source tables.
This activity definition differs from the signed mean rates used by the existing
ranked-combination flux analysis.

### Validation and explicit reference storage

Validate a completed manuscript and/or reaction-activity run:

```bash
PYTHONPATH=src:. python -m eml4alk.verification --run-root results/runs/reaction_activity
# Optionally compare with a previous analysis/tables directory (CSV or CSV.GZ).
PYTHONPATH=src:. python -m eml4alk.verification --run-root results/runs/reaction_activity --compare-to /path/to/previous/analysis/tables
```

Checks cover fit coverage, every paired ratio and summary, solver diagnostics,
PNG decoding, SVG parsing, strict PDF parsing and embedded PDF fonts. Existing manuscript runs also
check predictions, ranks and sensitivity coverage. Numerical comparison permits
floating-point differences (`rtol=1e-7`, `atol=1e-10`) and compares the same reaction
and condition definitions. Visual inspection of the exported maps remains necessary.

Normal calculations and redraws write only to `results/runs/<run_id>/`; they do
not overwrite the adopted reference figures. Save a checked selection explicitly:

```bash
PYTHONPATH=src:. python -m eml4alk.curation --run-root results/runs/reaction_activity
# To explicitly replace an existing adopted selection:
PYTHONPATH=src:. python -m eml4alk.curation --run-root results/runs/reaction_activity --replace
```

The default destination is `results/reference/`; `--destination PATH` selects
another root. Curation validates the current files again, then writes only:

- `hill/figures/`: the two adopted maps, each in PNG/PDF/SVG.
- `hill/tables/`: 4032 source activities (42 × 2 × 2 × 24), the 2016 paired
  activities, and 48 contrast summaries, compressed losslessly as CSV.GZ.
- `hill/validation/`: numerical and format checks, plot definitions, file hashes,
  and available source/comparison/layout records.

The existing NPZ fit archives, `manifest.csv` and preprocessed training data are
preserved. The artifact manifest records both source and retained-file hashes.
Only the six adopted figure exports are excepted from Git's blanket image ignore
rules. The previous broad `results/published/integrated_20261026/` collection is
available in PR history and is no longer part of the current file tree.

Run the regression checks with:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

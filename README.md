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
before generating figures.

Run all commands below from the same directory with this environment active.

## Run the analysis

```bash
python run_pipeline.py
```

This runs the existing manuscript analyses for both models and the additional
mechanistic analyses for the Hill model, using the accepted fits and matching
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
check differed. The numerical check is retained in the curated run's validation
files, and the supplied training targets and fit acceptance remain unchanged.

Default runs reuse the supplied preprocessing table and corresponding fits;
`--estimate` repeats preprocessing from raw data. See [data/README.md](data/README.md)
for the input format and preprocessing procedure.

## Additional mechanistic analyses

The additional analyses currently use the supplied **42 accepted Hill fits**.
They do not refit parameters or assess independent biological evidence.
Newly estimated ensembles are not yet supported by this additional workflow;
use `--estimate --stage manuscript` for new estimation and the existing analyses.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_pipeline.py --workers 8 --run-id full_analysis
python run_pipeline.py --stage manuscript --model all --workers 8 --run-id manuscript_only
python run_pipeline.py --stage mechanistic --model hill --workers 8 --run-id additional_analysis
```

Independent fits run in separate processes. Pair rankings and selection of
leading pairs still use the complete ensemble. Every default run uses both
models for the manuscript analyses; additional mechanistic analyses apply to Hill.

The additional stages are: model dictionary; baseline trajectories; full reaction
activity; Sankey; reaction-level control; strong inhibition; fitted-variable
associations; activity/control consistency; focused Sankey; differential activity maps; paired variant ratios;
complete-factorial mechanism swaps; stricter validation; mechanism attribution.
Numerical tables retain fit identifiers and paired variant comparisons.

The baseline, activity and local-control solves use the configured dynamics
tolerance (currently relative and absolute tolerances of 1e-6). Strong inhibition
and mechanism swaps retain relative tolerance 1e-6 and stricter absolute tolerance
1e-8, or tighter values if configured. Independent swap validation uses 1e-8/1e-10.
Mechanistic sampling remains 0–1800 seconds at one-second intervals. These methods
use time-integrated absolute **net** reaction rates; this differs from the signed
mean rates in the original ranked-pair analysis. Reaction-control coefficients
also differ from the original constraint-preserving parameter sensitivities.
The fitted viability calculations retain their original 1e-4 tolerance.

Additional tables and figures occupy analysis-specific subdirectories of
`results/runs/<run_id>/hill/analysis/tables/` and `figures/`. Validation records are
in `analysis/validation/`; larger mechanism checkpoints are in `analysis/checkpoints/`.
No reports, biological benchmarking or presentations are generated.

To resume after a failed stage, retain the same run ID and settings:

```bash
python run_pipeline.py --stage mechanistic --model hill --run-id additional_analysis --mechanistic-from control --workers 8
```

Stage names are `dictionary`, `baseline`, `activity`, `sankey`, `control`, `strong`,
`associations`, `consistency`, `focused-sankey`, `differential-sankey`, `variant-ratios`, `swaps`,
`swap-validation`, and `swap-analysis`. Resume only after checking completed-stage
inputs and settings. Swap checkpoints reject changed source or fit fingerprints.

To redraw the additional figures from saved tables and checkpoints:

```bash
python run_pipeline.py --stage mechanistic-plots --model hill --run-id additional_analysis
```

The differential activity maps are the preferred focused network figures.
For each reaction and condition, colour is `log2(median_i(A_V3_i/A_V1_i))`
and the printed label is that median paired ratio. Here `A` is the 0–30 minute
integral of absolute net reaction rate and `i` indexes the 42 accepted fits.
Width is proportional to the square root of the median of all 84 activities
(both variants pooled), with no minimum-width floor. Both conditions share
the same width and colour scales. These maps show selected signalling routes,
not conserved material flow or output control. The companion distribution
plot shows every fit, the median and interquartile range for each reaction;
colour does not encode statistical significance. Linear-width focused Sankeys
remain available in working runs for absolute-activity comparisons; the curated
collection selects the differential maps and their paired distributions.

To generate only this comparison from an existing run (no ODE solves):

```bash
PYTHONPATH=src:. EML4ALK_ANALYSIS_DIR="$PWD/results/runs/additional_analysis/hill/analysis" python -m eml4alk.mechanistic.build_differential_activity_map
```

This does not solve ODEs or refit parameters. Derived plotting tables may be
regenerated. Both plotting workflows use `publication_style.py`, Arial, and the
configured PNG/PDF/SVG export formats. Arial is discovered from installed fonts,
`EML4ALK_ARIAL_DIR`, or Windows Fonts when running in WSL.

The current pipeline follows the student's figure numbering: 50% pair inhibition
is the main analysis (Figures 4–5); 80% and 10% pair inhibition are supplementary.
This is separate from the fixed 80% ALK-inhibition background used in the
mechanistic comparisons.

To validate a complete run and optionally compare with a previous additional-analysis directory:

```bash
PYTHONPATH=src:. python -m eml4alk.verification --run-root results/runs/full_analysis
PYTHONPATH=src:. python -m eml4alk.verification --run-root results/runs/full_analysis --compare-to /path/to/previous/outputs
```

Working outputs remain ignored by Git. Selected figure source tables, final
figures and machine-readable validation can be retained under `results/published/`.
Runtime logs, checkpoint archives, narrative reports and presentations are excluded
from that curated collection.

After numerical and figure validation, prepare a new curated collection locally:

```bash
PYTHONPATH=src:. python -m eml4alk.curation --run-root results/runs/full_analysis --destination results/published/full_analysis
```

The destination must be new. Its manifest records the selected files, checksums,
lossless CSV compression and the reproduction command. This command does not
stage, commit or push anything.

## Curated results and checks

The [integrated_20261026 collection](results/published/integrated_20261026/manifest.json)
contains selected figures, their numerical source tables and validation records.
The preferred network figures are the differential activity maps in
`hill/analysis/figures/differential_activity/`; their source tables and all paired
fit values are in the corresponding `tables/differential_activity/` directory.
CSV files in this collection are compressed losslessly; `pandas.read_csv` reads
them directly. Full working outputs and the alternative linear-width maps stay
under the ignored `results/runs/` directory.

The October 26 collection reuses the complete October 16 numerical analysis.
The student's updated main/supplementary pair tables are mapped byte-for-byte
from the previously calculated 50%, 80% and 10% inhibition results. The current
pipeline regenerated the figures and baseline time courses. The original source
manifest and the mapping record are preserved under `validation/`; no fitting
or drug-pair simulations were repeated for this presentation update.

Run the lightweight pipeline regression checks with:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

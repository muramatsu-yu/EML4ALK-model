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

This runs both models using the accepted fits and matching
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
`<model>/analysis/figures/`. With the supplied fits, each model writes the
same 29 numbered panels, using its own simulations. In the paper, the
mass-action files numbered **S1A–B** correspond to **S9A–B**, and the
mass-action files numbered **5A–C** correspond to **S10A–C**.
Without `--run-id`, a new directory is named using Japan time. Reusing an explicit
run ID can overwrite analysis outputs; choose a new name to retain earlier results.

Settings are in [config.yaml](config.yaml). To select another configuration:

```bash
python run_pipeline.py --config path/to/config.yaml
```

Relative data and results paths are resolved from the configuration file's directory.
Use `--stage prediction` or `--stage sensitivity` for the corresponding numerical
outputs without figures. Run `python run_pipeline.py --help` for all options.

ERK/AKT pathway comparisons cover target-pair preference, single-target and
second-target effects, and signal ratios after variant-setting substitutions.
They use the 42 accepted Hill fits or the 43 accepted mass-action fits and are
included in `all` and `prediction`. To calculate only these numerical tables:

```bash
python run_pipeline.py --model hill --stage pathway --run-id pathway
```

## Redraw figures

```bash
python run_pipeline.py --stage plots --run-id existing_run
```

Replace `existing_run` with a completed analysis directory under `results/runs/`.
This overwrites its figures using saved tables and the original fit archives;
only baseline time courses are recalculated. Add `--model hill` or
`--model mass_action` to redraw one model.

If an older run has the prediction and sensitivity tables but lacks the
mass-action pathway tables for Figures 4B, 7A and 7B, run
`python run_pipeline.py --model mass_action --stage pathway --run-id existing_run`
before redrawing it.

For the pathway-only run above, use the same stage:

```bash
python run_pipeline.py --model hill --stage plots --run-id pathway
```

This redraws the Hill pathway-comparison figures without ODE solves.
Their methods and table definitions are in [analysis/README.md](analysis/README.md).

Use this for styling changes while keeping the analysis settings unchanged.
Changes to models, parameters or numerical settings require a new analysis run.
Full analysis runs require saved tables for all three pair-inhibition strengths
and sensitivity; older runs missing these tables need a full analysis first.
Pathway-only runs require their four numerical tables and fitted-parameter
table. This stage requires `--run-id` and cannot be combined with `--estimate`.

Figure 4 pairs the protein integrals (A) with the variant-substitution signal
ratios (B). Figure 5 combines 10%, 50%, and 80% per-target inhibition for
each model. Panels A and B compare the two
backgrounds without HRG. Panel C shows the top pairs without background ALK
inhibition or HRG. See the [manuscript figure index](analysis/README.md)
for the full numbering and the corresponding figure directories.

## Re-estimate parameters

To preprocess the [raw measurements](data/viability_data.csv), estimate new
parameters and run the downstream analysis:

```bash
python run_pipeline.py --estimate --run-id new_fits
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

Default runs reuse the supplied preprocessing table and corresponding fits;
`--estimate` repeats preprocessing from raw data. See [data/README.md](data/README.md)
for the input format and preprocessing procedure.

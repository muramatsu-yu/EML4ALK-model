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

This runs the manuscript analyses for both models and the reaction-activity maps
for Hill, using the accepted fits and matching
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

Default runs reuse the supplied preprocessing table and corresponding fits;
`--estimate` repeats preprocessing from raw data. See [data/README.md](data/README.md)
for the input format and preprocessing procedure.

## Reaction-activity maps

The added Hill analysis uses the supplied 42 accepted fits and the existing model
reactions. It produces Figure 3A (untreated) and Figure 3B (80% virtual ALK
inhibition), including the ERBB1 and ERBB2/3 binding/phosphorylation of Shc before
the shared GS input. The existing 50% combination-inhibition Figures 4–5 and the
80%/10% supplementary analyses retain their original numbering.

```bash
# Recalculate reaction activity and draw the two network maps.
python run_pipeline.py --stage mechanistic --model hill --run-id complete_figures
# Redraw the network maps from that run's saved activities, without ODE solves.
python run_pipeline.py --stage mechanistic-plots --model hill --run-id complete_figures
# Run only the existing manuscript analyses for both models.
python run_pipeline.py --stage manuscript --run-id manuscript_analysis
```

Reaction activities and paired comparisons are written to
`hill/analysis/tables/reaction_flux/` and `tables/differential_activity/`.
The maps are written to `hill/analysis/figures/differential_activity/`, as
`Figure3A_reaction_activity_untreated` and
`Figure3B_reaction_activity_alk_inhibition_80`, each in PNG/PDF/SVG.
The paired table has 2016 rows (42 fits × 2 conditions × 24 reactions), and the
summary has 48 rows. The supplied Hill fits are required; a run containing newly
estimated archives or mismatching fitted parameters raises an error. Use
`--estimate --stage manuscript` for new estimation and the original analyses.

**Figure 3 caption.** Activity is the 0–30 minute integral of the absolute net
reaction rate, sampled every second with the configured BDF dynamics tolerance.
Ribbon width is proportional to the square root of the median activity pooled
across V1 and V3 (84 observations), with no minimum-width floor. Labels show the
median of the 42 within-fit V3/V1 ratios; colour encodes its log2 value using the
shared `coolwarm` scale in reverse: **higher V3 activity is blue, lower is red**.
Both conditions share width and colour scales. Activity is not conserved material
flow, output control or statistical significance. The source tables retain the
paired values and interquartile summaries. This differs from the signed mean
flux used in the existing combination-inhibition analysis.

The rank-difference heatmap retains its existing colour direction: a lower
numerical rank for V3 is blue. Combination labels use the shared pathway colour
for each protein; separators and annotations retain their normal colour.

## Save and redraw reference figures

Regular calculations and redraws write to `results/runs/<run_id>/`. Save the
complete figures and required source tables explicitly after checking the run:

```bash
PYTHONPATH=src:. python -m eml4alk.curation --run-root results/runs/complete_figures
# Explicitly update previously saved figures and tables.
PYTHONPATH=src:. python -m eml4alk.curation --run-root results/runs/complete_figures --replace
```

This requires both models' manuscript outputs and Hill's reaction-activity maps.
Use `--model hill` or `--model mass_action` to save only one complete model set.
`--destination PATH` changes the reference root. The selection contains 32 Hill
figures and 30 mass-action figures, each in PNG/PDF/SVG (186 exports in total).
The current pipeline does not generate Figure 1.

- `results/reference/<model>/figures/`: all generated manuscript figures.
- `results/reference/<model>/tables/`: the CSV.GZ source tables required for redraw.

Existing NPZ archives, `manifest.csv` and preprocessed training data are retained.
Validation logs, source-hash inventories and comparison records are not stored
in reference or tracked by Git. Tests remain in the repository; local checks and
reports can be kept under the ignored `results/runs/` directory.

To redraw the full saved reference set in a new working run:

```bash
mkdir -p results/runs/reference_redraw
cp results/reference/processed_training_data.csv results/runs/reference_redraw/
for model in hill mass_action; do
  mkdir -p results/runs/reference_redraw/$model/analysis
  cp -r results/reference/$model/tables results/runs/reference_redraw/$model/analysis/
  find results/runs/reference_redraw/$model/analysis/tables -maxdepth 1 -name '*.csv.gz' -exec gunzip {} +
done
python run_pipeline.py --stage plots --run-id reference_redraw
python run_pipeline.py --stage mechanistic-plots --model hill --run-id reference_redraw
```

The manuscript redraw recalculates baseline time courses from the saved fits;
other figures use the saved tables. The reaction-map redraw requires only the
integrated activity table. Neither command writes back to reference.

Run the regression checks with:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

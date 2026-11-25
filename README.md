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

To select one model and name its output directory:

```bash
python run_pipeline.py --model hill --run-id hill_analysis
python run_pipeline.py --model mass_action --run-id mass_action_analysis
```

Outputs are saved under `results/runs/<run_id>/`, with numerical CSV files in
`<model>/analysis/tables/` and PNG, PDF and SVG figures in
`<model>/analysis/figures/`. In the [manuscript outputs](results/reference/manuscript/),
the mass-action files numbered S1A–B and 5A–C correspond to manuscript panels
S9A–B and S10A–C, respectively.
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
Keep the model, simulation and treatment settings from the original run. A redraw
uses the current settings to recalculate baseline time courses and label saved
pair predictions. It overwrites the figures in that run. Add `--model hill` or
`--model mass_action` to redraw one model.
The `plots` stage requires `--run-id` and cannot be combined with `--estimate`.

## Re-estimate parameters

To preprocess the [raw measurements](data/viability_data.csv), estimate new
parameters and run the downstream analysis:

```bash
python run_pipeline.py --estimate --run-id new_fits
```

Add `--model hill` or `--model mass_action` to estimate one model. Estimation can
take substantial time. Seeds 1–50 are used by default; adjust `estimation.seed_start`,
`estimation.seed_end` and `estimation.workers` in `config.yaml` as needed
(`workers: -1` uses all available CPUs). Resuming with the same run ID reuses
completed seeds. Start estimation with a new run ID if you change the input
data, model or settings that affect how fits are calculated or accepted.

Each seed saves an NPZ parameter archive, and `manifest.csv` records fit quality.
With the supplied configuration, downstream analyses and figures use all fits
in that run with RMSE ≤ 14, including fits saved before resuming.

The default analysis uses the original viability targets and accepted fits.
Repeating [preprocessing](data/README.md) with `--estimate` can give different
targets across environments. In a WSL2 run, the differences across 340 training
conditions had an RMSE of 0.41 percentage points (maximum absolute difference
3.79 points). Some accepted fits exceeded the cutoff when rescored against
these targets.

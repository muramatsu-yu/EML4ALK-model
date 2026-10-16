# Viability dataset

`viability_data.csv` contains the cell-viability measurements used for model
parameter estimation. The data are provided in tidy format, with one row per
measurement.

## Columns

| Column | Meaning |
| --- | --- |
| `drug` | Drug whose concentration was varied: `ERL`, `SAP`, `LOR`, `MEKi`, or `AKTVIII`. |
| `with_hrg` | Whether heregulin was added. |
| `with_fixed_lor` | Whether fixed-dose lorlatinib was combined with the drug listed in `drug`. |
| `variant` | EML4-ALK variant, `V1` or `V3`. |
| `concentration` | Concentration of `drug`, in micromolar (µM). |
| `replicate` | Replicate number within each experimental condition. |
| `viability` | Measured cell viability, in percent. |

When `with_fixed_lor` is true, lorlatinib is applied at 0.00312 µM in
addition to the drug listed in `drug`. For a `drug=LOR` row,
`concentration` is the lorlatinib concentration and `with_fixed_lor` is false.

## Preprocessing

For new parameter estimation with `--estimate`, each curve identified by
`(drug, with_hrg, with_fixed_lor, variant)` is fitted to a three-parameter
logistic function. The fit minimizes mean absolute error over positive-dose
replicates. The fitted upper asymptote is normalized to 100%, and the fitted
values at positive concentrations are used as targets for parameter
estimation. Normalized replicate means and standard deviations are used in
the dose-response figures.

Normal reference runs read `../results/reference/processed_training_data.csv`,
which preserves the experimental normalization and targets used with the
published parameter sets. It contains fitted targets, normalized replicate
summaries and logistic-curve coefficients. It is an experimental input table;
all model simulations are recalculated for each run.

# Threat Desk: Offline PSI Monitoring — Stage 3 Experimental Milestone

**Status:** exploratory offline implementation complete; production calibration not established
**Date:** 2026-12-22
**Runtime:** 219.04 seconds
**Validation:** operator reports 87 tests passing, including seven correction tests

**How to read this milestone.** The counts and unused partition described below refer to the calibration run on 22 December 2026. The [paired shifts](PAIRED_SHIFTS.md) and [reserved evaluation](EVALUATION_RESULTS.md) document subsequent work. The 10,000 rows reserved for drift had already been scored during classifier validation.

## Executive summary

Stage 3 evaluates fixed-reference Population Stability Index (PSI) monitoring under different batch sizes, additive pseudocounts, and controlled synthetic perturbations. The runner read the saved model and frozen reference specification without modifying either. It used the calibration half for scoring and reserved the other 10,000 rows for future evaluation. The application and database were unchanged.

The corrected zero-mass experiment now shows a dose response for features with eligible nonzero observations. `Fwd PSH Flags` PSI rises from 0.001275 to 0.003040 to 0.007887 at requested magnitudes 5%, 15%, and 30%. `FIN Flag Count` rises from 0.001109 to 0.002398 to 0.006020. `Fwd URG Flags` has zero eligible nonzero observations and correctly remains unchanged; this is a control case, not a failed perturbation.

`Flow Duration` is non-monotonic in the corrected numerical shift experiment: PSI is 0.154806, 0.149646, and 0.146351 at 0.25, 0.5, and 1.0 reference IQR. PSI measures divergence from a fixed reference, not perturbation magnitude, so monotonicity is not guaranteed. In addition, a fresh random 20% of rows is selected at each magnitude, confounding dose-response comparisons. Use nested, paired row selections before interpreting the trend.

## 1. Motivation and boundaries

The goal is to evaluate an offline drift-monitoring method before designing alert logic. PSI is a marginal feature-distribution comparison, not attack probability or classifier accuracy.

- Reference distributions are frozen in `reports/psi_reference_training_v1.json`.
- Reference-derived bins/categories remain fixed.
- Missingness, infinities, underflow, overflow and constant-feature novelty are separate quality signals.
- No retraining, API/dashboard/database integration or production alert threshold is included.

## 2. Data partition and reproducibility

- Seed: `20261222`.
- Calibration population: 10,000 observations; class counts `{'0': 8036, '1': 1964}`.
- Reserved final evaluation population: 10,000 observations; class counts `{'0': 8036, '1': 1964}`.
- Reference rows used for independent evaluation: `0`.
- Batch sizes: `[1000, 5000]`; smoothing values: `[0.1, 0.5, 1.0]`.
- Repetitions: `{'1000': 30, '5000': 30}`.
- Sampling: without replacement within each replicate; replicates overlap; same sampled indices paired across smoothing values.
- Frozen reference SHA-256: `1c90c9693fd4c968699f6588f974d31049ef02b5d8b440dcbbfaa8ab7233cdb6`.
- Training sample SHA-256: `424911bb73b0456321fdab75296255c00572ad3a689a3605e7a518f3657c7b26`.
- Model SHA-256 recorded for provenance: `7e5dad8c88634a3935c009c1818acca9c8c39b117acd69fa8c8405093516e061`.
- Runtime: 219.04 seconds. Peak RSS was not measured (`null`).

The reserved 10,000 rows were not used. Calibration rows are held out from model fitting but drawn from the same source sample, so they do not establish generalization to future traffic. Resamples overlap across repetitions; percentiles are empirical resampling summaries, not independent-trial confidence intervals. Smoothing comparisons are paired by sample indices within each batch size.

## 3. Architecture and mathematical method

Each feature uses a frozen strategy: quantile-binned numeric, zero-heavy with a separate zero category, constant reference (novel-value rate instead of ordinary PSI), or all-invalid/unscorable.

For category counts `r_i` (reference) and `c_i` (monitoring), additive pseudocount `alpha` is applied to every category and each distribution is normalized separately:

`p_i = (r_i + alpha) / (sum(r) + K*alpha)`
`q_i = (c_i + alpha) / (sum(c) + K*alpha)`
`PSI = sum_i ((p_i - q_i) * ln(p_i / q_i))`

`K` is the number of categories. Positive smoothing keeps empty categories finite. At alpha zero, a zero-probability category can produce infinite divergence; regression tests cover that case. Alpha is an additive count per category, not a probability percentage. Fixed reference edges send values below/above reference bounds to underflow/overflow categories.

## 4. Batch-size and smoothing results

Aggregate summaries are over feature-by-repetition PSI observations, not independent trials.

### Mean PSI comparison

|   batch_size |   smoothing |   feature_observations |     mean |   median |      std |      p95 |   maximum |
|-------------:|------------:|-----------------------:|---------:|---------:|---------:|---------:|----------:|
|         1000 |         0.1 |                   2100 | 0.006192 | 0.005392 | 0.004568 | 0.014654 |  0.044927 |
|         1000 |         0.5 |                   2100 | 0.009592 | 0.008847 | 0.004441 | 0.018014 |  0.034575 |
|         1000 |         1   |                   2100 | 0.013894 | 0.013103 | 0.004351 | 0.022281 |  0.033106 |
|         5000 |         0.1 |                   2100 | 0.001162 | 0.000971 | 0.000901 | 0.002945 |  0.005669 |
|         5000 |         0.5 |                   2100 | 0.001554 | 0.00138  | 0.000884 | 0.003265 |  0.005874 |
|         5000 |         1   |                   2100 | 0.002068 | 0.001894 | 0.000876 | 0.003769 |  0.006327 |

### Original versus corrected run

The original and corrected runs share the seed and source/reference hashes, but code changes alter random-number consumption and sample selections. These are descriptive comparisons, not a perfectly paired causal estimate of the code correction.

|   batch_size |   smoothing |   mean_original |   mean_corrected |   mean_delta |   p95_original |   p95_corrected |   maximum_original |   maximum_corrected |
|-------------:|------------:|----------------:|-----------------:|-------------:|---------------:|----------------:|-------------------:|--------------------:|
|         1000 |         0.1 |        0.005835 |         0.006192 |     0.000358 |       0.01365  |        0.014654 |           0.029592 |            0.044927 |
|         1000 |         0.5 |        0.009252 |         0.009592 |     0.00034  |       0.016732 |        0.018014 |           0.032557 |            0.034575 |
|         1000 |         1   |        0.013569 |         0.013894 |     0.000324 |       0.020946 |        0.022281 |           0.036374 |            0.033106 |
|         5000 |         0.1 |        0.001186 |         0.001162 |    -2.4e-05  |       0.003038 |        0.002945 |           0.007448 |            0.005669 |
|         5000 |         0.5 |        0.001581 |         0.001554 |    -2.6e-05  |       0.003403 |        0.003265 |           0.007649 |            0.005874 |
|         5000 |         1   |        0.002095 |         0.002068 |    -2.7e-05  |       0.003918 |        0.003769 |           0.008096 |            0.006327 |

At batch size 1,000, mean PSI is 0.006192, 0.009592, and 0.013894 for smoothing 0.1, 0.5, and 1.0. At batch size 5,000, it is 0.001162, 0.001554, and 0.002068. Larger batches have lower observed PSI variability relative to the frozen reference in this calibration population; larger pseudocounts increase scores in this run. Neither trend identifies the most correct smoothing value. Choose smoothing using formula validation and benign-data calibration, not by preferring larger or smaller scores.

### Maximum feature PSI

|   batch_size |   smoothing |     mean |   median |      std |      p95 |   maximum |   repetitions |
|-------------:|------------:|---------:|---------:|---------:|---------:|----------:|--------------:|
|         1000 |         0.1 | 0.019202 | 0.018579 | 0.006013 | 0.025031 |  0.044927 |            30 |
|         1000 |         0.5 | 0.021615 | 0.021256 | 0.004087 | 0.027342 |  0.034575 |            30 |
|         1000 |         1   | 0.025815 | 0.025439 | 0.003519 | 0.031553 |  0.033106 |            30 |
|         5000 |         0.1 | 0.003734 | 0.00361  | 0.000719 | 0.004624 |  0.005669 |            30 |
|         5000 |         0.5 | 0.004003 | 0.003891 | 0.00069  | 0.004853 |  0.005874 |            30 |
|         5000 |         1   | 0.004451 | 0.004334 | 0.000676 | 0.005326 |  0.006327 |            30 |

The maximum across 70 scored features is relevant to a future system-wide rule because multiple feature comparisons increase the chance of an extreme score. At batch size 1,000, mean maximum PSI is 0.019202, 0.021615, and 0.025815 across smoothing 0.1, 0.5, and 1.0. At 5,000, it is 0.003734, 0.004003, and 0.004451. Because replicates overlap, these percentiles are descriptive, not independent-trial confidence bounds.

## 5. Zero-mass correction

### Before correction

The original results had identical PSI at all three magnitudes for each tested feature; `Fwd PSH Flags` was 0.290830 at 5%, 15%, and 30%. The old CSV did not record eligible counts or realized proportions, so it cannot establish exact row counts. The repeated score was consistent with the intervention saturating available nonzero rows at the first magnitude.

### After correction

| feature        |   magnitude |   eligible_nonzero_count |   actual_modified_count |   original_zero_proportion |   modified_zero_proportion |   realized_shift_magnitude |      psi |
|:---------------|------------:|-------------------------:|------------------------:|---------------------------:|---------------------------:|---------------------------:|---------:|
| Fwd PSH Flags  |        0.05 |                      216 |                      10 |                     0.9568 |                     0.9588 |                     0.002  | 0.001275 |
| Fwd PSH Flags  |        0.15 |                      216 |                      32 |                     0.9568 |                     0.9632 |                     0.0064 | 0.00304  |
| Fwd PSH Flags  |        0.3  |                      216 |                      64 |                     0.9568 |                     0.9696 |                     0.0128 | 0.007887 |
| Fwd URG Flags  |        0.05 |                        0 |                       0 |                     1      |                     1      |                     0      | 0.000545 |
| Fwd URG Flags  |        0.15 |                        0 |                       0 |                     1      |                     1      |                     0      | 0.000545 |
| Fwd URG Flags  |        0.3  |                        0 |                       0 |                     1      |                     1      |                     0      | 0.000545 |
| FIN Flag Count |        0.05 |                      161 |                       8 |                     0.9678 |                     0.9694 |                     0.0016 | 0.001109 |
| FIN Flag Count |        0.15 |                      161 |                      24 |                     0.9678 |                     0.9726 |                     0.0048 | 0.002398 |
| FIN Flag Count |        0.3  |                      161 |                      48 |                     0.9678 |                     0.9774 |                     0.0096 | 0.00602  |

For `Fwd PSH Flags`, 216 rows were eligible; 10, 32, and 64 were modified. Zero proportion rose from 0.9568 to 0.9588, 0.9632, and 0.9696, and PSI rose at each magnitude. For `FIN Flag Count`, 161 rows were eligible; 8, 24, and 48 were modified. Zero proportion rose from 0.9678 to 0.9694, 0.9726, and 0.9774, and PSI rose at each magnitude. Selections are nested so larger interventions include the smaller intervention's changed rows.

`Fwd URG Flags` had 0 eligible nonzero observations. No rows were modified; zero proportion remained 1.0 and PSI remained 0.000545. This is expected because no eligible values existed.

## 6. Controlled perturbation diagnostics

### Flow Duration numeric shift

|   magnitude |      psi |   before_underflow_count |   after_underflow_count |   before_overflow_count |   after_overflow_count |
|------------:|---------:|-------------------------:|------------------------:|------------------------:|-----------------------:|
|        0.25 | 0.154806 |                        1 |                       1 |                       0 |                      0 |
|        0.5  | 0.149646 |                        1 |                       0 |                       0 |                      4 |
|        1    | 0.146351 |                        1 |                       1 |                       0 |                      6 |

PSI falls as the requested positive shift grows. This is not automatically a defect: divergence may decrease if a perturbation moves an already-different batch closer to the reference distribution. The current implementation also chooses a fresh random 20% of valid rows at each magnitude, so different selected rows confound the comparison. Reference bin crossings and underflow/overflow counts also vary. Before claiming dose-response behavior, use nested selections, record pre/post bin counts, and optionally test both positive and negative shifts. Monotonic PSI is still not guaranteed mathematically.

`Destination Port` and `Total Fwd Packets` rise across the tested numeric magnitudes in this run, but this does not establish a universal monotonicity rule.

### Missingness

For `Destination Port`, missing counts rise exactly from 250 to 750 to 1,500 out of 5,000, while PSI rises from 0.001396 to 0.001725 to 0.002907. `Flow Duration` PSI is 0.004471, 0.003376, 0.004864; `Total Fwd Packets` is 0.001831, 0.001525, 0.001559. Missing observations are excluded from finite category proportions rather than represented as a PSI category, so missingness should be monitored separately.

### Constant-feature novelty

Novelty rates match requested 1%, 5%, and 20% for tested constant features. Ordinary PSI is `null` for constant-reference features by design; novelty rate is the applicable metric.

### Underflow and overflow

For `Destination Port`, injected underflow/overflow counts match 250, 750, and 1,500 rows; PSI is approximately 0.454270, 1.538683, and 3.341268. For `Flow Duration`, one pre-existing underflow remains in addition to injected rows, yielding 251, 751, and 1,501 underflow counts. Distinguish pre-existing counts from injected deltas.

### Fixed smoothing in controlled shifts

Controlled perturbations use fixed `alpha = 0.5`; the batch/smoothing sensitivity experiment uses 0.1, 0.5, and 1.0. This makes the controlled magnitudes comparable under one scoring convention, but does not measure how perturbation response varies with smoothing. A robustness follow-up could repeat these shifts at all three smoothing values using the same base batch and nested selections.

## 7. Plotting and reproducibility

The execution transcript confirms matplotlib was initially absent (`ModuleNotFoundError`), then installed as 3.11.2. The separate plotting utility subsequently created PNGs from existing CSVs without rerunning the experiment. This was a missing optional dependency, not a failure of the PSI calculations.

Use the project environment at the repository root. The run requires the original data/training_sample.csv in its original row order and the matching trusted models/logistic_regression_baseline.joblib. The current requirements include Matplotlib 3.11.2 for plots. The local sample and generated reports are excluded from this change. A fresh checkout alone cannot reproduce the measurements.

For the launcher, restore the original frozen reference as described in [local setup](LOCAL_LAUNCH.md). Regeneration can change its file hash. Use the commands below only in a separate experimental checkout with matching inputs. Reuse existing files only after verifying their provenance. Choose an unused output folder for each run.

```powershell
if (!(Test-Path .\reports\reference_profile_training_v1.json)) {
    python -m src.build_reference_profile
    if ($LASTEXITCODE) { throw "Profile generation failed" }
}
if (!(Test-Path .\reports\psi_reference_training_v1.json)) {
    python -m src.psi_monitor --output .\reports\psi_reference_training_v1.json --smoothing 0.5 --bins 10
    if ($LASTEXITCODE) { throw "PSI specification generation failed" }
}
```

Run the tests and experiments from the same directory.

```powershell
python -m pytest -q

python -m src.stage3_psi_experiments `
  --spec .\reports\psi_reference_training_v1.json `
  --output-dir .\reports\stage3_psi_v2_reproduction `
  --seed 20261222 `
  --repetitions 30 `
  --batch-sizes 1000 5000 `
  --smoothing 0.1 0.5 1.0

python -m src.plot_stage3_reports `
  --reports-dir .\reports\stage3_psi_v2_reproduction
```

Use a new output directory for each run; nonempty output directories are protected from overwrite. Exact results may vary with dependency versions or code revision.

### Reading the calibration outputs

The command above selects 1,000 and 5,000 rows per batch. The runner defaults also include 100, 500 and 10,000. It reuses the same sampled rows across smoothing settings. Repetitions can overlap, so their percentiles describe resampling variation.

| Output | What to check |
| --- | --- |
| `experiment_config.json` | Run settings, input identity and partition details |
| `per_repetition_scores.csv` | Individual feature scores for each sample and smoothing setting |
| `per_feature_summary.csv` | Variation across repetitions for each feature |
| `aggregate_summary.csv` | Overall comparisons across settings |
| `per_repetition_max_feature.csv` | Largest feature score per repetition, useful when reviewing many features together |
| `controlled_shift_results.csv` | Responses to controlled perturbations, including missingness and out-of-range values |

These diagnostics do not establish an operational alert threshold.

## 8. Failed approaches and corrections

- **Saturated zero-mass intervention:** requested counts were based on the whole batch and capped at eligible nonzero rows. Corrected to calculate from eligible rows and use nested selections.
- **Silent plot omission:** optional plotting swallowed `ImportError`. A separate plotting command now reports missing dependencies and can reuse existing CSVs.
- **Integer-to-float assignment:** pandas 3.0.6 rejected fractional perturbations in integer columns. Synthetic batches convert the affected column to float before assignment.
- **Assuming monotonic PSI:** PSI is divergence, not a linear perturbation-size measure. Numeric shift row selection is currently not paired/nested across magnitudes and needs correction for stronger inference.
- **Treating missingness as PSI:** invalid values are excluded from finite-bin proportions; quality rates must be separate.

## 9. Limitations and provisional decision

- Calibration rows come from the same source sample as training, although excluded from model fitting.
- Resamples overlap; percentiles are not independent-trial confidence intervals.
- Synthetic shifts are diagnostics, not realistic attacks or benign operational traffic.
- Controlled shifts use fixed alpha 0.5.
- Peak memory was not measured.
- No alert thresholds, retraining, API/dashboard, or database changes are included.
- Representative benign capture-period calibration and historical capture-day evaluation remain necessary.

**Provisional offline candidate:** retain batch sizes 1,000 and 5,000 and smoothing 0.1, 0.5, 1.0 for continued paired sensitivity analysis. If an interim single configuration is required for development plumbing, batch 1,000 with alpha 0.5 is a practical reference point, not a production recommendation. Do not derive alert thresholds from this run. Before opening the reserved evaluation partition, fix numeric-shift pairing, define the benign calibration protocol, and freeze the decision rules.

# Threat Desk evaluation results

[Project overview](../README.md) · [Evaluation protocol](RESERVED_EVALUATION.md) · [Capture-day studies](GENERALIZATION_AND_FINAL_SCOPE.md)

## What the classifier caught

At a threshold of 0.60 the saved logistic regression model caught 1,841 of 1,964 attack flows. Of 2,518 attack predictions, 677 were false alarms. An analyst would therefore need to review about 27 false alarms per 100 flagged flows on this sample.

| Actual class | Predicted benign | Predicted attack | Total |
|---|---:|---:|---:|
| Benign | 7,359 | 677 | 8,036 |
| Attack | 123 | 1,841 | 1,964 |
| Total | 7,482 | 2,518 | 10,000 |

| Metric | Internal recheck |
|---|---:|
| Accuracy | 92.00% |
| Attack precision | 73.11% |
| Attack recall | 93.74% |
| Attack F1 | 82.15% |
| Specificity | 91.58% |
| False positive rate | 8.42% |
| False negative rate | 6.26% |
| Balanced accuracy | 92.66% |
| Matthews correlation coefficient | 0.7808 |
| ROC area | 0.9761 |
| Precision–recall area, trapezoidal | 0.9064 |
| Average precision | 0.9065 |

The original training script scored the full 20,000-row validation set. These 10,000 records belong to that set. Use this classification table as a consistency check. The separate 566,149-row random test contains 24,104 rows with exact feature overlap with training, according to the [saved audit](../reports/generalization_dossier.json). Disjoint index files alone cannot rule out repeated feature vectors.

![Classification at 0.60 and maximum PSI across ten batches](figures/reserved-evaluation.png)

## What changed across batches

The drift study reserved these 10,000 flows until the reference and protocol were fixed. Ten disjoint batches of 1,000 mixed-class observations follow random split order. The x-axis gives batch numbers, not a timeline.

| Measurement | Result |
|---|---:|
| Mean PSI across 700 scores | 0.009935 |
| Mean of ten batch maxima | 0.022542 |
| Largest PSI, Flow Duration in batch 2 | 0.032246 |
| Constant features with new values | 0 of 8 |
| Missing cells | 20 |
| Parse errors, infinities and out-of-range observations | 0 |

Flow Bytes/s and Flow Packets/s each contributed ten missing cells. The mean of the batch maxima was close to the exploratory value of 0.021615 at the same batch size and smoothing. These results do not set an alert threshold. Low marginal drift can coexist with classification errors.

## What changes on another capture day

In a separate experiment, logistic regression retrained for the Thursday holdout produced 9.94 false positives per 1,000 benign flows on Wednesday validation and 148.77 on Thursday. Attack recall on Thursday was 0.45%. The training sample and threshold policy differed from the internal recheck. The failure of the Wednesday false-alarm budget to transfer is a reason to test on new captures before deployment.

## Local performance

| Measurement | Result |
|---|---:|
| Warm single-row median / 95th percentile, 100 calls | 2.49 / 3.89 ms |
| One 10,000-row prediction call | 47.87 ms |
| Throughput for that call | 208,893 flows/s |
| Mean drift time per 1,000 rows | 457 ms |
| Peak process memory before plotting | 379.36 MiB |

The single-row benchmark repeatedly used one row. Batch timing excludes HTTP, capture, storage and rendering. Memory includes process setup and input loading. These are measurements on one machine.

## Reproduction

The recorded Windows run used Python 3.12.10, NumPy 2.5.4, pandas 3.0.6 and scikit-learn 1.9.1. The evaluator at commit `cf0f5b0` checks the original dataset, model and reference hashes. The recorded run passed preprocessing reconstruction and the three-way index-file audit.

With matching local inputs, run `python -m src.reserved_evaluation --check` first. Follow the [protocol](RESERVED_EVALUATION.md) for a fresh reproduction. Existing results under `reports/reserved_evaluation_v1/` are protected. The figure comes from the original evaluation export. Keep source CSVs, databases and model binaries local.

# Threat Desk | Reserved evaluation protocol v1

Freeze this protocol before scoring. Run from the repository root in the same environment as V3 with matplotlib available. The offline runner does not start the API or write to SQLite.

1. Run `python -m pytest -q`.
2. Run `python -m src.reserved_evaluation --check`. This reads labels for partitioning and verifies input hashes, schema, fit statistics and the V3 calibration prefix without computing reserved scores. If the sample, threshold validation and test index arrays exist it checks uniqueness, expected lengths and pairwise disjointness. Missing arrays leave provenance unverified. Matching index files alone cannot establish which data were historically used.
3. Run `python -m src.reserved_evaluation --run` once. It repeats the same checks. Existing output directories are protected. Preserve the generated reports and record the Git commit.

## Scope and endpoints

Use the original model and its 78 raw inputs in artifact order. The 100,000-row sample was split with stratification and seed 42. The initial training script evaluated all 20,000 validation rows. Seed 20261222 divides that population into calibration and reserved halves. Only the latter 10,000 are scored here. Treat classification as an internal recheck with prior exposure. The README's 566,149-row random test and separate capture-day experiments answer different questions. Related or duplicate flows can cross random partitions.

Attack is class 1. Predict attack when probability is at least 0.60. Report TP, FP, TN, FN, attack precision, recall, F1, specificity, false positive and negative rates, accuracy, balanced accuracy, MCC, ROC area, trapezoidal PR area and average precision. No threshold optimization or model selection. Compare attack recall with false positive rate. No claimed operational target.

Use ten consecutive, non-overlapping groups of 1,000 in reserved split order. These are mixed-class random batches, not temporal observations or a benign-only calibration. Use the frozen PSI reference with smoothing 0.5. Report the maximum available feature PSI per group and its feature, alongside feature-level scores, invalid cells, out-of-range counts and constant-feature novelty. Scores are descriptive. Do not tune alerts or claim attack detection from PSI.

## Outputs in reports/reserved_evaluation_v1

- evaluation.json contains metrics, environment, provenance and benchmarks.
- batch_drift.csv contains ten summaries. feature_drift.csv contains 780 feature records.
- evaluation.pdf and evaluation.png show the same four panels.

Timing covers in-process prediction after warm-up on one repeated row (100 calls), one bulk call and PSI per batch. Peak memory is process high-water memory through scoring before plotting, including setup and input loading. It may be unavailable. Machine load affects these figures. They exclude HTTP and dashboard work. The generated files contain aggregate results and hashes, without raw flow records or predictions.

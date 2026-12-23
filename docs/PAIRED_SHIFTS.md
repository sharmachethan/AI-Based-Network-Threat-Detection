# Threat Desk | Paired numerical shifts

Run from the repository root with the project environment active.

```powershell
python -m pytest tests/test_paired_shifts.py -q
python -m pytest -q
python -m src.paired_shifts
```

The runner checks the input hashes against reports/stage3_psi_v2/experiment_config.json. Keep the original training sample, model, frozen PSI specification and v2 configuration in their existing locations. A mismatch or an existing output directory stops the run. Preserve any partial outputs separately before retrying.

## Design

Reconstruct the v2 stratified partitions using the same input order, labels and seeds. The source CSV is read to recover the split. Only fit rows supply IQRs and only the first 5,000 calibration rows supply monitoring observations. Reserved rows receive no scores. Hash matching checks input identity against v2. Exact historical partition identity also depends on the original splitting implementation and software versions.

For each of Destination Port, Flow Duration and Total Fwd Packets, draw 30 selections of 20% of finite values rounded down, without replacement within each draw. Each selection starts from the original batch at 0, 0.25, 0.5 and 1 training IQR, with smoothing 0.1, 0.5 and 1. The same selected positions apply across all 12 conditions for that feature and repetition. An index digest records pairing. The baseline repeats by design. Each score uses the original feature bins with the project's calculate_psi function.

## Interpretation

The 1,080 rows in paired_scores.csv include the baseline, realized changes and before/after quality measurements. The 36 groups in paired_summary.csv summarize sensitivity to the row choice. The PNG and PDF show median changes from baseline with empirical 10th–90th percentiles. Curves can overlap. These are descriptive ranges on one fixed batch. They cannot estimate independent traffic variability. Check paired_config.json for versions and hashes.

PSI need not increase monotonically. Increases can move values closer to reference proportions or leave them in the same bin. Synthetic arithmetic can produce fractional packet counts or impossible port values. These are mathematical diagnostics only. Do not infer attack detection, model accuracy or operational thresholds from this study.

# Benign-flow feature-shift audit

Run `python -m src.audit_feature_shift` with the original capture CSVs and
the local saved model artifact. The script uses the model's 78 feature names
for its schema, samples at most 4,000 labelled rows per source CSV, and
describes only the sampled BENIGN rows. It writes
`reports/feature_shift_wednesday_benign.json` without overwriting an
existing report. It does not fit a model or change the API artifact.

The completed report contains 78 feature summaries. Compared with the
Wednesday benign sample, the largest ranked median differences were
approximately 0.046 Wednesday interquartile ranges on Friday, 0.15 on
Tuesday, 0.33 on Thursday, and 1.0 on Monday. These are descriptive
comparisons of sampled medians, not model performance measurements.

This audit does not explain the large capture-day detection failures on
its own. It excludes features whose Wednesday interquartile range is zero
from the ranking; it also cannot reveal differences confined to feature
tails, attack flows, or combinations of features. Sampling is capped per
source file, so pooled days are not weighted by their full flow counts.
The source data comes from CIC-IDS2017, not independent live traffic.

Keep the existing held-out test results untouched. Do not select features,
models, or thresholds using these test-day observations and then describe
the same held-out days as independent tests.

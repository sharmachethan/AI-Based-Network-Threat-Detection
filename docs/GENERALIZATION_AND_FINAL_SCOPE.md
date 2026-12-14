# Generalization exhibit and final project scope

## What has been built

Threat Desk is a local analyst prototype with a 78-feature flow classifier, a
FastAPI service, SQLite persistence, bounded CSV and recorded Suricata EVE
imports, incident correlation, analyst status and notes, an audit trail, a
responsive installable web interface, Streamlit views, and automated CI tests.
The web interface is a PWA shell. It is not a native mobile client, a packet
sniffer, or a secure remotely deployed service.

The Evaluation exhibit is generated **only from seven saved reports**. It checks
that the random-split audit and the Tuesday, Thursday and Friday holdout reports have
consistent record counts, confusion matrices, source-label error counts,
capture files and class distributions. Generate it with:

```powershell
.\.venv\Scripts\python.exe -m src.generalization_dossier
```

The deterministic output is `reports/generalization_dossier.json`. It is a
derived presentation artifact, not a newly run model experiment. Open
`/console/` → **Evaluation** to review it, or request
`GET /evaluation/generalization`. An investigation can be downloaded from its
detail pane as a JSON case record, including linked evidence and the audit
history. Keep case exports local because they can contain network identifiers
and analyst notes.

## What the actual evidence says

| Protocol | Logistic Regression | Histogram Gradient Boosting |
|---|---:|---:|
| Random-split test, 566,149 rows | 93.67% recall; 38,483 false positives | 94.89% recall; 192 false positives |
| Friday held out, uniform 60,000-row training sample | 99.42% recall; 403,462 false positives | 0.54% recall; 9,138 false positives |
| Friday held out, attack-enriched 60,000-row training sample | 99.59% recall; 404,123 false positives | 0.82% recall; 14,796 false positives |
| Tuesday held out, uniform 90,000-row training sample | 98.92% recall; 425,392 false positives | 99.99% recall; 213,953 false positives |
| Tuesday held out, attack-enriched 90,000-row training sample | 91.69% recall; 408,168 false positives | 67.94% recall; 5,564 false positives |
| Thursday held out, attack-enriched 75,000-row sample; Wednesday budget threshold | 0.45% recall; 67,950 false positives | 82.63% recall; 59,323 false positives |

The random-split overlap audit found 24,104 test rows with an exact training
feature-vector match. Friday contains 703,245 flows, of which 414,322 are benign
and 288,923 are labelled attacks. The source attack labels **Bot, DDoS and
PortScan** are absent from the non-Friday training sample in both holdout
experiments. The uniform tree model misses all Bot and DDoS rows, and 157,376
of 158,930 PortScan rows. In contrast, the uniform logistic model produces
approximately **974 false alerts per 1,000 benign Friday flows**. The models
were *retrained* for the Friday experiments, so a random-split score cannot be
treated as the same fitted model's Friday score.

Tuesday contains 445,909 flows, including 432,074 benign and 13,835 attacks.
Its FTP-Patator and SSH-Patator source labels are absent from Tuesday's
non-Tuesday training sample. The attack-enriched tree finds 3,973 of 7,938
FTP-Patator flows (50.05%) and 5,427 of 5,897 SSH-Patator flows (92.03%),
while generating 12.88 false positives per 1,000 benign flows. Under the same
sampling *approach* on Friday, the tree finds 0 Bot, 0 DDoS and 2,379 of
158,930 PortScan flows (1.50%), with 35.71 false positives per 1,000 benign
flows. The source captures, training rows (90,000 versus 60,000), attack mix
and class prevalence differ across days. These are two within-dataset stress
tests, not a matched cross-day model ranking. The Wednesday-selected threshold
was chosen to retain 80% attack recall, not to meet a false-alarm budget;
neither held-out day is guaranteed to achieve that recall.

The exploratory Thursday experiment set a different threshold policy **before
testing Thursday**: maximize Wednesday attack recall while allowing at most 10
false positives per 1,000 benign validation flows. Neither model reached the
80% recall goal on Wednesday (Logistic Regression 32.82%; tree 39.90%). Thursday
has 458,968 flows, including 456,752 benign and 2,216 attacks. The tree's
Thursday recall is 82.63%, but its 59,323 false positives are **129.88 per
1,000 benign**, nearly 13 times the illustrative validation budget, and its
attack precision is only 2.99%. Logistic Regression finds just 10 attacks and
generates 67,950 false positives. The raw source labels for Thursday web
attacks contain a replacement character from decoding the original CSV; the
human-readable category names below omit that unreadable separator. The tree
finds 1,255/1,507 Web Attack Brute Force, 568/652 Web Attack XSS, 6/21 Web
Attack Sql Injection and 2/36 Infiltration flows. These are within-dataset
source labels and the small Infiltration and Sql Injection counts are especially
uncertain. The Thursday experiment uses a different training set and threshold
policy than the Tuesday and Friday studies; a cross-day score ranking is invalid.

Absent source labels in this dataset do not prove detection of a real zero-day
attack. All three days remain part of CIC-IDS2017, from one broader collection, and
the source files are not a new organization's traffic. The current model is a
research baseline; no operational false-alarm budget has been met.

## What would make the final project stronger

1. **Research gate.** The Thursday budget experiment is complete and failed
   to meet the joint validation goal; its alert budget also failed on test.
   Do not adjust its model or threshold using Thursday labels and call a rerun
   independent validation. Investigate feature quality, day-dependent
   distributions, missingness, class prevalence and source-label limitations.
   State the protocol before any new test. A genuinely independent site or
   later time period is needed before operational claims.
2. **Model decision.** The 10-per-1,000 budget is illustrative research, not
   a production-safe alert limit: at high flow volume it could still overwhelm
   analysts. Neither model met both recall and budget on Wednesday validation,
   and the Thursday test violated the budget. Retain the current decision-support
   scope and do not silently replace the deployed saved artifact with the
   random-split tree model.
3. **Input contract.** For any live use, implement and test a flow extractor
   whose 78 features, units, directionality, missing-value behavior and time
   windows reproduce the training pipeline. Recorded EVE JSON is separate
   signature evidence; it cannot be fed directly into the flow classifier.
4. **Operational gate.** Add identity and access controls, secure transport,
   retention policy, backups and monitoring before remote or multi-user use.
   Measure end-to-end import and storage latency and analyst alert workload on
   representative data. The current warmed-model benchmark excludes these.
5. **Presentation gate.** Capture genuine screen images of the demo, attach the
   accepted college confirmation letter, and keep the report, code revision,
   model artifact and saved metrics aligned. The PWA can be demonstrated at
   phone width, but a standalone native app is not necessary for this goal.

This ordering addresses the main scientific limitation before increasing the
interface footprint. A larger UI cannot compensate for failed transfer to a
different capture day.

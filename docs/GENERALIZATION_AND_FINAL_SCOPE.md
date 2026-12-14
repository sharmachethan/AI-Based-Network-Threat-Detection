# Generalization exhibit and final project scope

## What has been built

Threat Desk is a local analyst prototype with a 78-feature flow classifier, a
FastAPI service, SQLite persistence, bounded CSV and recorded Suricata EVE
imports, incident correlation, analyst status and notes, an audit trail, a
responsive installable web interface, Streamlit views, and automated CI tests.
The web interface is a PWA shell. It is not a native mobile client, a packet
sniffer, or a secure remotely deployed service.

The new Evaluation exhibit is generated **only from four saved reports**. It
checks that the random-split audit and the Friday holdout reports have consistent
record counts, confusion matrices, source-label error counts, capture files and
class distributions. Generate it with:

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

The random-split overlap audit found 24,104 test rows with an exact training
feature-vector match. Friday contains 703,245 flows, of which 414,322 are benign
and 288,923 are labelled attacks. The source attack labels **Bot, DDoS and
PortScan** are absent from the non-Friday training sample in both holdout
experiments. The uniform tree model misses all Bot and DDoS rows, and 157,376
of 158,930 PortScan rows. In contrast, the uniform logistic model produces
approximately **974 false alerts per 1,000 benign Friday flows**. The models
were *retrained* for the Friday experiments, so a random-split score cannot be
treated as the same fitted model's Friday score.

Absent source labels in this dataset do not prove detection of a real zero-day
attack. Friday remains part of CIC-IDS2017, from one broader collection, and
the source files are not a new organization's traffic. The current model is a
research baseline; no operational false-alarm budget has been met.

## What would make the final project stronger

1. **Research gate.** Repeat a preregistered capture-separated protocol on at
   least one further held-out day, with a distinct validation day. Keep the
   untouched test labels out of model and threshold selection. Record per-label
   recall, benign false-positive rate, precision, PR curves and uncertainty.
   Compare models under the same split and training budget. The full source CSVs
   are required on the development laptop; no new accuracy can be claimed from
   this repository alone.
2. **Model decision.** Define an acceptable alert budget before tuning. If no
   model meets both recall and that budget, report that as a result and retain
   the current decision-support scope. Do not silently replace the deployed
   saved artifact with the random-split tree model.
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

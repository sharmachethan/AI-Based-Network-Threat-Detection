# Threat Desk · AI-Based Network Threat Detection and Analysis

Threat Desk is a local analyst workstation for CIC-IDS2017 network flows. A logistic regression pipeline classifies each flow. Analysts can review predictions and recorded Suricata alerts, investigate incidents and compare batches with the training distribution.

[Setup](#setup) · [Drift monitor](#offline-ml-drift-monitoring) · [Evaluation results](docs/EVALUATION_RESULTS.md) · [Capture-day limitations](docs/GENERALIZATION_AND_FINAL_SCOPE.md) · [Demo guide](docs/DEMO_AND_HANDOVER.md)

**Scope.** This academic prototype works with extracted features and recorded events. It has no live packet capture or authenticated remote access. Run both services on loopback.

| Evidence | Result | Interpretation |
|---|---|---|
| Original random test, 566,149 flows | 93.67% attack recall, 73.08% precision | Related flows may cross the random split |
| Internal recheck, 10,000 flows | 92.00% accuracy, 677 false alarms, 123 missed attacks | Previously scored during baseline validation |
| Reserved drift evaluation, 10 batches | Largest feature PSI 0.032246 | Descriptive comparison with fixed training bins |
| [GitHub Actions run 13](https://github.com/sharmachethan/AI-Based-Network-Threat-Detection/actions/runs/51561444635) | 138 tests passed on Python 3.12 at `39eb3c4` | Software checks using synthetic fixtures |

Capture-day results varied sharply. Review the [generalization study](docs/GENERALIZATION_AND_FINAL_SCOPE.md) before interpreting random-split scores as evidence for deployment.

## Features

- Drift Monitor for CSV quality checks and per-feature distribution comparisons
- Drift History for saved batch summaries, trend charts and paired run comparisons
- Binary classification of network flows as benign or attack
- Data validation and preprocessing
- Logistic Regression pipeline with median imputation, feature scaling, and class weighting
- FastAPI endpoints for health checks, predictions, and prediction history
- SQLite storage for prediction records
- Streamlit dashboard for prediction analytics and risk visualization
- Model explanations based on feature contributions
- Held-out evaluation and classification-threshold comparison
- Automated tests for API, database, and dashboard functionality
- Incident correlation using an explicit grouping key, analyst status and notes,
  audit trail, and CSV export (local prototype)
- Bounded CSV batch prediction with per-row results and a dashboard import page
- Recorded Suricata EVE alert import with duplicate handling and incident links
- Responsive, same-origin analyst console with incident queue, evidence review,
  batch uploads and measured evaluation summaries

## Technology Stack

- Python
- Pandas and NumPy
- scikit-learn
- FastAPI and Uvicorn
- Streamlit
- SQLite
- Pytest

## Project Structure

```text
NetworkThreatDetection/
├── data/             # Local datasets, database, and generated files
├── models/           # Trained model artifacts
├── reports/          # Evaluation reports and test results
├── src/
│   ├── api.py
│   ├── dashboard.py
│   ├── database.py
│   ├── drift_api.py
│   ├── psi_monitor.py
│   ├── reserved_evaluation.py
│   ├── pages/         # Drift Monitor, Drift History and analyst views
│   └── ...           # Data preparation and evaluation scripts
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Run these PowerShell commands from the repository root with Python 3.12 installed. The test suite uses a disposable synthetic model, so a clean checkout can run tests without private artifacts.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

### Local files by task

| Task | Required local input |
|---|---|
| Prediction API and analyst console | Trusted fitted pipeline at `models/logistic_regression_baseline.joblib` |
| Drift Monitor and API scoring | Frozen `reports/psi_reference_training_v1.json` with 78 features |
| Saved drift history | Local API on port 8000 and writable `data/` for SQLite |
| Reserved evaluation | Matching model, frozen reference and `data/training_sample.csv`. Original index arrays enable the additional overlap check |

These inputs are kept locally. A clean checkout alone cannot reproduce the measured model results. Only load a trusted model. Keep the original frozen files for the [reserved evaluation](docs/RESERVED_EVALUATION.md).

## Run the Application

On Windows with the evaluated model and reference in place, use **one** of these commands from the project root. The launcher starts both services. Press Ctrl+C once to stop them.

```powershell
.\Start-ThreatDesk.ps1          # Dashboard
.\Start-ThreatDesk.ps1 -Demo    # Dashboard, analyst console and Swagger UI
```

See the [launcher and clean installation guide](docs/LOCAL_LAUNCH.md) for preflight checks and browser options.

### Manual startup

Start the FastAPI service in one terminal:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health
- Analyst console: http://127.0.0.1:8000/console/

Activate the same environment in a second terminal and start Streamlit.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run src/dashboard.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit, normally http://127.0.0.1:8501.

Open **Model Evaluation** for classification evidence or **Drift Monitor** for batch comparisons. **Drift History** reads saved summaries from FastAPI.

The **Analyst console** is a separate responsive browser interface served by
FastAPI at `/console/`. It displays the most recent 200 predictions, recorded
alerts and incidents, supports analyst status/notes, local CSV and EVE imports,
and shows saved random-split versus capture-day evaluation reports. Open it on
the same computer, including a phone-sized browser window for demonstrations.
It requires the running backend and is not a standalone Android application.
The local API has no authentication; do not expose it to a public network just
to access the console from a physical phone.

The console includes an optional installable web-app manifest, mobile navigation,
searchable incidents, recent flow activity, and summarized import results. A
supporting browser may offer **Install app** on `localhost` or `127.0.0.1`.
Installation adds a standalone launcher for this same browser interface; the API
must still be running on that device. It does not provide offline detection,
background monitoring, a native Android package, or safe remote phone access.
Using a separate physical phone would require a secure authenticated deployment.

## Model Evaluation

The saved held-out random test evaluation at classification threshold 0.60 reports:

| Metric | Result |
|---|---:|
| Test records | 566,149 |
| Accuracy | 91.96% |
| Attack precision | 73.08% |
| Attack recall | 93.67% |
| Attack F1-score | 82.11% |
| Benign F1-score | 94.81% |
| ROC-AUC reference | 97.61% |

The ROC-AUC value is referenced from the original evaluation using the same model and test split; it was not recalculated in the threshold-specific evaluation run.

### Evaluation limitations

- The train/test split is random, so related network flows may appear in both sets.
- These results do not establish generalization to previously unseen attack families.
- Threshold selection changes the trade-off between false alarms and missed attacks.
- Model predictions and feature contributions are decision-support signals, not proof that a flow is malicious or benign.

Detailed results are available in the `reports/` directory.

## Run Tests

Git ignores the local JUnit report because it includes machine-specific details.

For a clean installation check, run `python tools/verify_clean_install.py` with Python 3.12, Git and package index access. It tests the current local commit in a temporary checkout. Uncommitted changes are excluded. See [local launch](docs/LOCAL_LAUNCH.md#clean-installation) for details.

To test the current working directory and generate the report, run

```powershell
python -m pytest -v --junitxml=reports/test_results.xml
```

Tests create a disposable synthetic Logistic Regression pipeline using `tests/conftest.py`
and point the API at it via `NETWORK_MODEL_PATH`. This checks API, storage, imports,
dashboard, console, and benchmark wiring without distributing the large dataset or
real saved model. Tests do **not** establish classification performance. Normal API
runs use `models/logistic_regression_baseline.joblib` unless you explicitly set that
environment variable. GitHub Actions runs the same synthetic-model tests on Python
3.12 after each push or pull request; check its status on GitHub after pushing.

See [demo and handover](docs/DEMO_AND_HANDOVER.md) for a guided presentation,
measured results, limitations, and a local real-model inference benchmark.

For a validated breakdown of **Tuesday, Thursday and Friday capture generalization**, including
source-label recall and false alerts per 1,000 benign flows, run
`python -m src.generalization_dossier` and open the Evaluation view. The derived
report is committed at `reports/generalization_dossier.json`; it does not run a
new model experiment. See [generalization and final scope](docs/GENERALIZATION_AND_FINAL_SCOPE.md)
for the evidence and the remaining research and deployment gates. Incident
details also offer a downloadable local JSON case record with linked evidence
and audit history.
The capture-day evaluator also accepts `--max-fp-per-1000 10` for a separate,
exploratory validation-budget threshold policy; see the scope document before
running a new held-out-day experiment.

## API Overview

| Endpoint | Purpose |
|---|---|
| `GET /` | API information |
| `GET /health` | Service health |
| `POST /drift/score` | Preview a raw UTF-8 CSV with Content-Type `text/csv` |
| `POST /drift/score?save=true` | Score and retain the aggregate summary |
| `GET /drift/history?limit=10` | Read recent summaries, newest first. Limit 1–100 |
| `POST /predict` | Classify a network flow |
| `GET /predictions` | Retrieve stored prediction records |
| `POST /predict/batch` | Analyze up to 1,000 feature rows from a raw UTF-8 CSV |
| `GET /incidents` | List correlated incidents; optional `status` and `limit` filters |
| `GET /incidents/{id}` | Incident details, linked alerts and audit trail |
| `PATCH /incidents/{id}` | Update incident status and analyst note |
| `GET /incidents/export.csv` | Export up to 200 recent incident summaries |
| `POST /events/ingest` | Import a small recorded Suricata EVE JSON-lines excerpt |
| `GET /events` | List normalized recorded alert metadata |
| `GET /incidents/{id}/export.json` | Download the local case record and audit history |
| `GET /evaluation/generalization` | Validated breakdown derived from saved evaluation reports |

Prediction requests must provide the expected model feature names and numeric values. Refer to the API documentation at `/docs` for the request schema.

## CSV batch demonstration

With the local model and `data/binary_network_flows.csv` available, generate a
small labelled-source sample **for demonstration only**:

```powershell
.\.venv\Scripts\python.exe -m src.create_batch_demo --count 20
```

Use `--attacks-only` to select rows labelled as attacks in the source data. The
result is `data/batch_demo.csv`; the source label is never exported to the API.
This is not a new held-out evaluation, and these are historical dataset flows,
not live traffic. The script skips non-finite feature rows and reports if it
cannot find any matching rows. The generated file stays in the ignored data
folder, outside Git.

Open the Streamlit **Batch Import** page, upload `data/batch_demo.csv`, and click
**Analyze and store flows** while FastAPI is running. Alternatively, send a raw
CSV body from PowerShell:

```powershell
curl.exe -X POST -H "Content-Type: text/csv" --data-binary "@data/batch_demo.csv" http://127.0.0.1:8000/predict/batch
```

The CSV header must contain `flow_id` and every exact model feature name;
`correlation_key` is optional. Unexpected or duplicate columns are rejected.
The API caps uploads at 2 MiB and 1,000 data rows. It checks CSV structure
before processing, then saves each valid row independently and reports failed
rows with their line numbers. A retry can create duplicate prediction history
records; inspect the result before retrying. Batch inputs should contain flow
features already extracted in the trained schema, not raw packets or Suricata
event records.

## Incident demonstration

The optional `correlation_key` field in `POST /predict` must be an explicit grouping
attribute, such as `source:192.0.2.5`. When a predicted attack carries this key,
the application links it to an open or investigating incident with the same key
if its timestamp falls within the preceding 30 minutes. Resolved incidents remain
closed; another alert starts a new incident. Benign predictions do not create
incidents. Repeated correlation of the same stored prediction is idempotent.

Submit two valid model feature payloads through `/docs`, each with a distinct
`flow_id` and the same `correlation_key`. Use input records that the trained model
classifies as attacks; arbitrary values may not trigger an incident. Open the
**Incidents** page in Streamlit to review linked alerts, set a status, add a note,
and inspect the audit trail. You can also use:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/incidents
```

The correlation key is supplied by the caller, not inferred from the 78 CIC-IDS2017
model features. Do not equate a shared key with proof of a shared attacker. The
database schema is extended in place at startup without removing earlier predictions.
The demo API is bound to `127.0.0.1`; it does not provide authentication or role
management and should not be exposed to a network. Recorded Suricata EVE events
are **not** directly compatible with the trained classifier's feature schema.

## Recorded Suricata alert demonstration

Start the local API and dashboard, then open the **Recorded security alerts**
page in Streamlit and upload `examples/suricata_eve_demo.jsonl`. Its two
invented example alerts share a documentation-only source IP and are grouped
into one incident; the intervening `flow` event is skipped. Open the
**Incidents** page to review the normalized signatures, source/destination IPs,
status and audit trail. Re-importing the same file reports duplicates instead
of adding duplicate alerts. This is recorded log ingestion, **not** live packet
capture or a second input schema for the ML classifier.

For a real, locally recorded Suricata EVE log, select a small excerpt of at most
2 MiB and 2,000 JSON lines. The endpoint accepts `application/x-ndjson` and
processes only `event_type: "alert"` lines with timezone-aware timestamps,
valid IP addresses, and an `alert` object containing signature and severity.
Non-alert lines are skipped. The database stores normalized metadata only,
deduplicates replays and correlates alerts by source IP within 30 minutes.
Signature severity 1 or 2 maps to high incident severity; 3 or 4 to medium.
This mapping is an application rule, not a calibrated ML probability.

```powershell
curl.exe -X POST -H "Content-Type: application/x-ndjson" --data-binary "@examples/suricata_eve_demo.jsonl" http://127.0.0.1:8000/events/ingest
```

Keep both services on loopback. The prototype lacks authentication, role permissions and network deployment controls. The 500-summary limit applies only to saved drift history.

## Reproducing earlier experiments

The following commands describe earlier studies. Read the [saved results and limitations](docs/GENERALIZATION_AND_FINAL_SCOPE.md) first. Keep original inputs and outputs intact. Repeating a study on the same records does not produce independent evidence.

### Compare the baseline with a tree model

The comparison runner requires the original `data/binary_network_flows.csv`,
`data/training_sample.csv`, the three index files (`sample_indices.npy`,
`threshold_validation_indices.npy`, `test_indices.npy`), and the original saved
Logistic Regression model. It first checks that the index sets are disjoint.
It trains a Histogram Gradient Boosting model on the same 80% of the 100,000-row
sample used to fit the baseline, selects its decision threshold **only** on the
separate 50,000-row validation set, and scores both models on the identical held-out
random test split. It reports precision, recall, F1, ROC-AUC, false positive rate,
false positives, and false negatives. Scoring reads the large CSV in chunks.

```powershell
.\.venv\Scripts\python.exe -m src.compare_models
```

The actual results are written to `reports/model_comparison.json` and displayed
on the dashboard's Model Evaluation page. The new model file is written to
`models/hist_gradient_boosting.joblib` (excluded from Git). The runner will not
overwrite either output; rename an old output before intentionally repeating it.
This script never changes the API's active baseline model. Its comparison does
not test unseen attack families or capture days, and its validation threshold
may fail to meet the same recall on the test set. Inspect the actual report before
making claims of improvement or changing the deployed model.

### Audit errors and duplicate feature vectors

Once the comparison has completed on your laptop, run:

```powershell
.\.venv\Scripts\python.exe -m src.audit_model_errors
```

This reads the local training sample and held-out test indices. It reconstructs
the 80,000 rows fitted by both models, checks whether test feature vectors exactly
match any of those training vectors, reports model metrics separately for matching
and nonmatching rows, and counts errors for each original attack label. It first
verifies that both confusion matrices reproduce the earlier comparison report.
The output is `reports/error_audit.json` and appears in the Model Evaluation page.

A low exact-match count does **not** rule out leakage: different flows from the
same capture or attack run can share context without identical feature vectors.
The hash comparison has a tiny collision risk. For a stronger generalization test,
collect source-file provenance and train afresh with whole capture groups held
out; the existing saved model was trained using a random split.

### Whole capture-day holdout

With the eight original source CSVs in
`MachineLearningCSV/MachineLearningCVE`, run:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_capture_holdout --test-day Friday --validation-day Wednesday
```

This evaluation *retrains* both Logistic Regression and Histogram Gradient
Boosting using capped uniform samples from every capture file outside Friday
and Wednesday. It selects each model's threshold from the **observed** scores
on a sampled Wednesday capture (the highest cutoff retaining at least 80%
validation attack recall, even when the cutoff is below 0.01) and
tests on **all labelled Friday source rows**. All Friday capture files are held
out, including DDoS, PortScan, and Bot traffic. It does not use the saved fitted
API model, change the API, delete data, or overwrite existing reports. The
output is `reports/capture_holdout_friday_val_wednesday.json`. Open the Model
Evaluation page to see its comparison and source-label breakdown.

The training sample is capped at 15,000 rows per source CSV; validation is capped
at 12,000 per CSV; held-out test files are scored in full. This is a different,
more demanding evaluation protocol from the saved random-split report, so do
not compare the numbers as if the training conditions were identical. It measures
transfer to a different capture day **within CIC-IDS2017**; it cannot establish
performance on live traffic or other organizations. A separate experiment with
another test day can be run by changing `--test-day` (choose a distinct
validation day with both benign and attack records).

If the uniform training sample contains very few attacks, run a separate
attack-enriched training experiment:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_capture_holdout --test-day Friday --validation-day Wednesday --balanced-train
```

This retains up to half of each training source file's sample quota for attack
rows when available, filling unused quota with the other class. The exact
sample counts and class mix are recorded in the new, separately named report
`reports/capture_holdout_friday_val_wednesday_balanced.json`. Wednesday
validation and Friday test captures retain their original class frequencies.
This experiment checks whether a sparse attack training sample contributed to
the earlier failure; it cannot make unseen attack families appear in training.

## Offline ML Drift Monitoring

The Population Stability Index (PSI) measures changes in individual feature distributions. A classifier uses a probability cutoff of 0.60. Drift scoring uses a smoothing pseudocount of 0.5 and has no operational alert cutoff.

1. Open **Drift Monitor** and compare **Synthetic baseline** with **Synthetic shift**. These examples illustrate changes in individual histograms.
2. For extracted flows, download the CSV header and supply only the 78 feature columns. The limit is 10 MiB and 10,000 rows. Inspect missing values separately from PSI.
3. Open **Drift History → Illustration** for a comparison without database writes. Under **Saved runs**, explicitly save a CSV summary to persist it. The API retains up to 500 summaries. The page groups the latest 100 by reference, smoothing, flow count and number of scored features.

The fixed reference uses 80,000 fit rows. Exploratory experiments used 10,000 calibration rows. The remaining 10,000 were reserved for drift. Each reserved batch scored 70 features using PSI and eight constant features using novelty rates.

![Internal validation confusion matrix, ROC and precision-recall curves, and maximum PSI in ten random batches](docs/figures/reserved-evaluation.png)

[Results and benchmarks](docs/EVALUATION_RESULTS.md) · [Calibration methodology](docs/THREAT_DESK_STAGE3_PSI.md) · [Paired shifts](docs/PAIRED_SHIFTS.md) · [Reserved protocol](docs/RESERVED_EVALUATION.md)

## Disclaimer

This is a machine-learning research and demonstration project. It does not replace a production intrusion detection system, network monitoring controls, or security analyst review.

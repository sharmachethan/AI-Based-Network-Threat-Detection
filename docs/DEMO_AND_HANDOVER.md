# Threat Desk: demo and handover

## Before the demonstration

Follow the [Windows setup guide](LOCAL_LAUNCH.md) first. You need the Python 3.12 environment, trusted evaluated model and matching frozen PSI reference. Run these commands from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\Start-ThreatDesk.ps1 -CheckOnly
```

The tests use a synthetic model. Preflight checks the local artifacts and ports. Resolve any failure before starting the demo.

For the optional flow import, reuse `data/batch_demo.csv`. If it is missing and you have the original `data/binary_network_flows.csv`, run `.\.venv\Scripts\python.exe -m src.create_batch_demo --count 20`. Skip flow import if neither file is available. Keep local data, databases and model files outside version control.

## Launch all three interfaces

```powershell
.\Start-ThreatDesk.ps1 -Demo
```

Keep this terminal open. The launcher starts both services on loopback. If the browser skips a tab, use the links below. Swagger UI may require internet access for its browser assets.

| Tab | What to show |
| --- | --- |
| [Dashboard](http://127.0.0.1:8501) | In Drift Monitor, compare Synthetic baseline with Synthetic shift. In Drift History, choose Illustration to compare runs without saving data. |
| [Analyst console](http://127.0.0.1:8000/console/) | Check the API connection and open the incident queue. Existing records remain visible. |
| [Swagger UI](http://127.0.0.1:8000/docs) | Expand `GET /health`, select **Try it out**, then **Execute**. Check for HTTP 200. |

PSI measures changes in feature distributions. A high value alone cannot establish an attack or a loss in classifier accuracy. Imports can write local records, so use the illustration for a read-only walkthrough.

After the demo, press Ctrl+C once in the launcher terminal. Wait for shutdown and run `.\Start-ThreatDesk.ps1 -CheckOnly` again to confirm both ports are free.

## Eight-minute guided demo

1. **Overview (1 minute).** Explain that trained flow classification and recorded signature alerts are separate evidence sources. Show predictions, incidents, and the evaluation summary.
2. **Flow import (2 minutes).** In Data import, upload `data/batch_demo.csv` under Network flow CSV; analyze and show per-row success or errors. These records come from historical data, not live traffic. Valid attack predictions create incidents only if the row carries a `correlation_key`; the demo CSV does not include one.
3. **Recorded alerts (2 minutes).** In Recorded EVE alerts, upload `examples/suricata_eve_demo.jsonl`. It contains two invented alert records and a non-alert flow line. Show the import results and the linked incident. Upload it again to show duplicate handling. Earlier demos may already have these records: a replay can report only duplicates.
4. **Analyst workflow (2 minutes).** Open Incidents, select the recorded-alert incident, add an investigation note, change the status, save, and show the evidence and audit trail. Export CSV if useful. Status and notes are local analyst decisions, not an automated response.
5. **Evaluation (1 minute).** Show the random-split metrics, exact feature overlap audit, and capture-day reports. Explain why the strong random-split tree score does not justify using it on new days.

In Evaluation, open **Capture-day generalization** to show Tuesday, Thursday
and Friday per-label recall and false alerts per 1,000 benign flows. The attack labels on
each held-out day are absent from that experiment's training sample; this does not establish
real-world zero-day performance. In an incident, use **Download case JSON** to
demonstrate a portable record of linked evidence and analyst audit history.
The exhibit is regenerated from the saved reports with
`.\.venv\Scripts\python.exe -m src.generalization_dossier` and adds no new
classification measurement.

The browser console and Streamlit pages share the same API and SQLite storage. Reset the local database only if you intentionally want a fresh demonstration; this would discard previous notes and history.

## Evidence to present

| Protocol | Observed result | Meaning |
|---|---|---|
| Random split, 566,149 test rows | Logistic Regression: attack recall 93.67%, precision 73.08%, 38,483 false positives. Histogram Gradient Boosting: recall 94.89%, precision 99.82%, 192 false positives. | A benchmark on related CIC-IDS2017 records, with 24,104 exact training-feature overlaps in the test set. |
| Whole Friday held out, Wednesday threshold validation, uniform capped training | Logistic Regression: 99.42% attack recall, 403,462 false positives. Tree: 0.54% recall, 9,138 false positives. | Generalization and false-alarm failure under this capture-day protocol. |
| Same holdout, attack-enriched training | Logistic Regression: 99.59% recall, 404,123 false positives. Tree: 0.82% recall, 14,796 false positives. | The sampled training class mix alone did not solve transfer to Friday. |
| Tuesday held out, Wednesday validation, attack-enriched training | Tree: 67.94% recall, 62.82% precision, 5,564 false positives (12.88 per 1,000 benign). | A more useful trade-off on Tuesday, but only 50.05% FTP-Patator recall; it does not repair Friday transfer. |
| Thursday held out, Wednesday validation, attack-enriched training and a validation budget of 10 false positives per 1,000 benign | Tree: 39.90% validation recall at 9.81 false positives per 1,000 benign; Thursday test recall 82.63%, precision 2.99%, 59,323 false positives (129.88 per 1,000 benign). | Neither model met the 80% validation recall goal; the tree's validation alert budget did not transfer to Thursday. |

The whole-day experiment retrains on capped samples from other source captures. It is not a score for the exact saved API artifact, and it does not establish live-network effectiveness. Friday also contains attack contexts absent from training. Explain that this project is a research and analyst workflow prototype, with documented failure cases. Do not present its output as a production IDS verdict.

## Local inference benchmark

After creating `data/batch_demo.csv`, run outside pytest:

```powershell
.\.venv\Scripts\python.exe -m src.benchmark_local
Get-Content .\reports\local_benchmark.json
```

This measures the **real saved API model** on at most 1,000 local feature rows, reporting median warmed batch throughput and median/p95 single-row prediction time. It writes `reports/local_benchmark.json` once; rename the report before a deliberate rerun. It excludes HTTP, SQLite, CSV parsing and feature extraction. Record machine specs and the generated JSON when reporting numbers. This timing is not a classification-quality test.

## Technical scope and next steps

The API loads a fixed Logistic Regression pipeline and accepts already extracted CIC-IDS2017 flow features. It is not packet capture. Suricata EVE import handles bounded recorded alert excerpts; these alerts are correlated by source IP and do not pass through the ML model. Incident matching is a heuristic using a caller-supplied key or normalized source IP and a 30-minute window. The application is local, has no user accounts or access controls, and should stay bound to `127.0.0.1`.

To develop a deployable IDS, collect representative captures with provenance, define a reproducible flow-extraction contract, train and calibrate on appropriate time/site separated data, validate on truly independent networks, measure alert load and latency end to end, and add authentication, observability, data retention and operational controls. The current results do not support a claim that those steps are complete.

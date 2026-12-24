# Start Threat Desk on Windows

From the repository root in PowerShell, run `.\Start-ThreatDesk.ps1`. The script uses the project's Python 3.12 virtual environment directly. No activation, administrator privileges or model retraining are needed.

| Command | Behaviour |
|---|---|
| `.\Start-ThreatDesk.ps1 -CheckOnly` | Check installed versions, pip consistency, files, reference and ports without starting a server |
| `.\Start-ThreatDesk.ps1` | Start the API and dashboard, then request a browser tab |
| `.\Start-ThreatDesk.ps1 -Demo` | Request dashboard, console and Swagger UI in separate browser tabs |
| `.\Start-ThreatDesk.ps1 -NoBrowser` | Start both services without opening a tab |
| `.\.venv\Scripts\python.exe -m src.launch_threatdesk` | Equivalent Python entry point if PowerShell scripts are disabled |

Keep the terminal open. Press Ctrl+C once and allow time for shutdown. The launcher only signals processes it started. It requests a stop first and terminates a child if it has not exited within six seconds. Run the check again to confirm both ports are available. If a service exits unexpectedly the launcher stops its companion. A startup timeout is 75 seconds per check. Do not close the terminal abruptly.

## First-time setup

Skip environment creation on a working installation. For a fresh clone, run the following from the root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Restore the trusted evaluated copies of `models/logistic_regression_baseline.joblib` and `reports/psi_reference_training_v1.json` from your local backup. The launcher pins the hashes from the reserved evaluation. A different reference, even one regenerated with a new timestamp, will fail this check. Remove unintended NETWORK_MODEL_PATH overrides from the shell. An intentional model change requires a new validated reference and review of the pinned hashes. The launcher never downloads models or installs packages.

## Demonstration

1. Stop earlier manual servers in their own terminals. Leave ports 8000 and 8501 free.
2. Launch and visit [Dashboard](http://127.0.0.1:8501). Check the [analyst console](http://127.0.0.1:8000/console/) and [API docs](http://127.0.0.1:8000/docs).
3. Open Drift Monitor and switch from Synthetic baseline to Synthetic shift. Use Drift History → Illustration for temporary comparisons. Avoid saving demo data as operational history.
4. Press Ctrl+C in the launcher terminal. Run the preflight check again.

Both servers bind to loopback. This is for a local demonstration. Startup probes confirm API health, console availability and Streamlit server readiness. Check the visible pages separately. Existing database records are retained. No traffic sample is needed to start the services.

## Faculty demonstration

Run `.\Start-ThreatDesk.ps1 -Demo` or `.\.venv\Scripts\python.exe -m src.launch_threatdesk --demo`.
The launcher checks the Swagger page and OpenAPI document before requesting all three tabs.
Browser settings determine tab placement. If a page does not appear, open its printed URL.
The Swagger UI may need internet access for its browser assets even when the API runs locally.
Check it on the presentation network. -CheckOnly starts no services. -NoBrowser suppresses
all browser requests, including in demo mode. Close old tabs yourself between demonstrations.

## Clean installation

Use `python tools/verify_clean_install.py` from the repository root **after committing**.
It clones the current local Git commit without working files into a temporary directory,
creates an isolated Python 3.12 environment, installs requirements, runs pip check and pytest,
and removes that temporary copy. The check needs Git and package index access. It does not
start the real services, read local model files or measure classifier performance.


import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
import csv
import io
from pydantic import BaseModel, Field

from src.database import (get_recent_predictions, save_prediction, correlate_prediction,
                          get_incident, list_incidents, update_incident, INCIDENT_STATUSES,
                          save_security_event, get_recent_security_events)
from src.events import normalize_eve_alert


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get(
    "NETWORK_MODEL_PATH", ROOT / "models" / "logistic_regression_baseline.joblib"
))

CLASSIFICATION_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.50
HIGH_RISK_THRESHOLD = 0.80
EXPLANATION_FEATURE_COUNT = 5
MAX_BATCH_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 1000
MAX_EVE_LINES = 2000


# --------------------------------------------------
# Load the trained model
# --------------------------------------------------

saved = joblib.load(MODEL_PATH)

model = saved["model"]
feature_columns = saved["feature_columns"]

classifier = model.named_steps["classifier"]
scaler = model.named_steps["scaler"]
imputer = model.named_steps["imputer"]

coefficients = classifier.coef_[0]


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="AI-Based Network Threat Detection API",
    description=(
        "API for network traffic threat detection and analysis. "
        "Classification threshold: 0.60. "
        "Explanations summarize model-based feature contributions."
    ),
    version="1.2.0",
)


# --------------------------------------------------
# Request and response schemas
# --------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    timestamp: str


class PredictionRequest(BaseModel):
    flow_id: str = Field(min_length=1, max_length=100)
    features: dict[str, float]
    correlation_key: str | None = Field(default=None, min_length=1, max_length=200)


class IncidentUpdate(BaseModel):
    status: str
    note: str = Field(default="", max_length=2000)


# --------------------------------------------------
# Prediction explanation
# --------------------------------------------------

def explain_prediction(feature_values, attack_probability):
    """
    Estimate feature contributions to the Logistic Regression
    decision score using standardized feature values.

    Positive contributions support the attack class.
    Negative contributions support the benign class.

    These are approximate model contributions, not causal evidence.
    """

    values = np.asarray(
        feature_values,
        dtype=float,
    ).reshape(1, -1)

    if values.shape[1] != len(feature_columns):
        raise ValueError(
            f"Expected {len(feature_columns)} features, "
            f"received {values.shape[1]}."
        )

    # Preserve feature names expected by the fitted imputer.
    feature_frame = pd.DataFrame(
        values,
        columns=feature_columns,
    )

    # Apply the same fitted preprocessing used during training.
    imputed = imputer.transform(feature_frame)
    standardized = scaler.transform(imputed)[0]

    # Approximate contributions to the linear decision score.
    contributions = standardized * coefficients

    strongest = np.argsort(
        np.abs(contributions)
    )[::-1]

    details = []

    for index in strongest[:EXPLANATION_FEATURE_COUNT]:
        contribution = float(contributions[index])

        if contribution > 0:
            direction = "supports attack"
        elif contribution < 0:
            direction = "supports benign"
        else:
            direction = "has negligible contribution"

        details.append(
            {
                "feature": feature_columns[index],
                "contribution": round(contribution, 4),
                "direction": direction,
            }
        )

    if attack_probability >= CLASSIFICATION_THRESHOLD:
        summary = (
            "Classified as attack because the estimated attack "
            f"probability ({attack_probability:.4f}) meets or exceeds "
            f"the {CLASSIFICATION_THRESHOLD:.2f} threshold."
        )
    else:
        summary = (
            "Classified as benign because the estimated attack "
            f"probability ({attack_probability:.4f}) is below "
            f"the {CLASSIFICATION_THRESHOLD:.2f} threshold."
        )

    return {
        "summary": summary,
        "method": (
            "Top absolute standardized-feature contributions from the "
            "fitted Logistic Regression coefficients; not causal evidence."
        ),
        "top_features": details,
    }


# --------------------------------------------------
# General endpoints
# --------------------------------------------------

@app.get("/", tags=["General"])
def home():
    return {
        "message": "Network Threat Detection API is running",
        "docs": "/docs",
        "health": "/health",
        "classification_threshold": CLASSIFICATION_THRESHOLD,
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["General"],
)
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------
# Network traffic prediction endpoint
# --------------------------------------------------

@app.post("/predict", tags=["Detection"])
def predict(request: PredictionRequest):
    received = set(request.features)
    expected = set(feature_columns)

    missing = sorted(expected - received)
    extra = sorted(received - expected)

    # Validate exact feature names.
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": (
                    "Feature names do not match the trained model."
                ),
                "missing_features": missing,
                "unexpected_features": extra,
            },
        )

    try:
        values = np.asarray(
            [
                request.features[name]
                for name in feature_columns
            ],
            dtype=float,
        )

        # Reject NaN and infinite values.
        if not np.isfinite(values).all():
            raise HTTPException(
                status_code=422,
                detail="Feature values must be finite numbers.",
            )

        # Preserve feature names during preprocessing.
        row = pd.DataFrame(
            [values],
            columns=feature_columns,
        )

        probabilities = model.predict_proba(row)[0]
        classes = list(model.classes_)
        attack_index = classes.index(1)

        attack_probability = float(
            probabilities[attack_index]
        )

        # Classification threshold is 0.60.
        predicted_class = int(
            attack_probability >= CLASSIFICATION_THRESHOLD
        )

        prediction_label = (
            "attack" if predicted_class == 1 else "benign"
        )

        # Risk bands remain independent of the classification threshold.
        if attack_probability >= HIGH_RISK_THRESHOLD:
            risk_level = "high"
        elif attack_probability >= MEDIUM_RISK_THRESHOLD:
            risk_level = "medium"
        else:
            risk_level = "low"

        explanation = explain_prediction(
            values,
            attack_probability,
        )

        timestamp = datetime.now(timezone.utc).isoformat()

        model_name = (
            "Logistic Regression baseline (threshold=0.60)"
        )

        # Store the complete explanation as JSON in the existing
        # explanation TEXT column. No database migration is required.
        explanation_json = json.dumps(
            explanation,
            ensure_ascii=False,
            allow_nan=False,
        )

        try:
            record_id = save_prediction(
                flow_id=request.flow_id,
                prediction=prediction_label,
                predicted_class=predicted_class,
                attack_probability=round(
                    attack_probability, 4
                ),
                risk_level=risk_level,
                model_name=model_name,
                created_at=timestamp,
                explanation=explanation_json,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Prediction was calculated but "
                    "could not be saved."
                ),
            ) from exc

        incident_id = None
        if request.correlation_key and predicted_class == 1:
            try:
                incident_id = correlate_prediction(
                    record_id, request.correlation_key, timestamp, risk_level
                )
            except Exception as exc:
                raise HTTPException(status_code=500,
                                    detail="Prediction saved, but incident correlation failed.") from exc

        return {
            "record_id": record_id,
            "flow_id": request.flow_id,
            "prediction": prediction_label,
            "predicted_class": predicted_class,
            "attack_probability": round(
                attack_probability, 4
            ),
            "classification_threshold": (
                CLASSIFICATION_THRESHOLD
            ),
            "risk_level": risk_level,
            "model": model_name,
            "timestamp": timestamp,
            "explanation": explanation,
            "saved_to_database": True,
            "incident_id": incident_id,
        }

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Unable to process feature values: {exc}",
        ) from exc


# --------------------------------------------------
# Prediction history endpoint
# --------------------------------------------------

@app.get("/predictions", tags=["Alerts"])
def list_predictions(
    limit: int = Query(default=20, ge=1, le=200),
):
    try:
        records = get_recent_predictions(limit)

        return {
            "count": len(records),
            "predictions": records,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve saved predictions.",
        ) from exc


@app.post("/predict/batch", tags=["Detection"])
async def predict_csv_batch(request: Request):
    """Process a small CIC feature CSV and report errors by physical data row.

    Rows are independently saved; a failed row does not roll back earlier rows.
    The endpoint accepts raw text/csv, not a multipart upload.
    """
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type != "text/csv":
        raise HTTPException(status_code=415, detail="Send a raw text/csv body")

    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BATCH_BYTES:
            raise HTTPException(status_code=413, detail="CSV exceeds 2 MiB limit")
        chunks.append(chunk)
    try:
        csv_text = b"".join(chunks).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="CSV must be UTF-8") from exc

    try:
        reader = csv.DictReader(io.StringIO(csv_text, newline=""), strict=True)
        headers = reader.fieldnames
        required = {"flow_id", *feature_columns}
        allowed = required | {"correlation_key"}
        if not headers or len(headers) != len(set(headers)):
            raise HTTPException(status_code=422, detail="Missing or duplicate CSV headers")
        if not required.issubset(headers) or set(headers) - allowed:
            raise HTTPException(status_code=422, detail={
                "missing_columns": sorted(required - set(headers)),
                "unexpected_columns": sorted(set(headers) - allowed),
            })
        # Read and validate the full bounded batch before writing any predictions.
        rows = []
        for row in reader:
            if len(rows) >= MAX_BATCH_ROWS:
                raise HTTPException(status_code=413, detail="CSV exceeds 1000-row limit")
            rows.append((reader.line_num, row))
    except csv.Error as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CSV: {exc}") from exc

    if not rows:
        raise HTTPException(status_code=422, detail="CSV contains no data rows")
    results = []
    for line, row in rows:
        if None in row or any(value is None for value in row.values()):
            results.append({"line": line, "error": "Incorrect number of columns"})
            continue
        try:
            payload = PredictionRequest.model_validate({
                "flow_id": row["flow_id"],
                "features": {name: row[name] for name in feature_columns},
                "correlation_key": row.get("correlation_key") or None,
            })
            prediction = await run_in_threadpool(predict, payload)
            results.append({"line": line, "flow_id": payload.flow_id,
                            "record_id": prediction["record_id"],
                            "prediction": prediction["prediction"],
                            "attack_probability": prediction["attack_probability"],
                            "incident_id": prediction["incident_id"]})
        except (ValidationError, HTTPException) as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else exc.errors(
                include_url=False, include_context=False, include_input=False
            )
            results.append({"line": line, "flow_id": row.get("flow_id"),
                            "error": detail})
    return {"rows": len(rows), "saved": sum("record_id" in row for row in results),
            "failed": sum("error" in row for row in results), "results": results}


@app.post("/events/ingest", tags=["Security events"])
async def ingest_recorded_eve(request: Request):
    """Import a bounded recorded Suricata EVE JSON-lines excerpt.

    Non-alert EVE records are skipped. No EVE value is passed to the ML model.
    """
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in {"application/x-ndjson", "application/jsonl"}:
        raise HTTPException(status_code=415, detail="Send raw application/x-ndjson")
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BATCH_BYTES:
            raise HTTPException(status_code=413, detail="EVE excerpt exceeds 2 MiB")
        chunks.append(chunk)
    try:
        lines = b"".join(chunks).decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="EVE excerpt must be UTF-8") from exc
    if not lines or len(lines) > MAX_EVE_LINES:
        raise HTTPException(status_code=413 if lines else 422,
                            detail="Send 1 to 2000 EVE JSON lines")
    results = []
    counts = {"saved": 0, "duplicates": 0, "skipped": 0, "failed": 0}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            counts["skipped"] += 1
            continue
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError("Each line must be a JSON object")
            if raw.get("event_type") != "alert":
                counts["skipped"] += 1
                continue
            event = normalize_eve_alert(raw)
            result = await run_in_threadpool(save_security_event, event)
            outcome = "duplicate" if result["duplicate"] else "saved"
            counts["duplicates" if result["duplicate"] else "saved"] += 1
            results.append({"line": line_number, "outcome": outcome,
                            "event_id": result["event_id"],
                            "incident_id": result["incident_id"]})
        except (ValueError, json.JSONDecodeError) as exc:
            counts["failed"] += 1
            results.append({"line": line_number, "error": str(exc)})
    return {"lines": len(lines), **counts, "results": results}


@app.get("/events", tags=["Security events"])
def list_recorded_events(limit: int = Query(default=100, ge=1, le=200)):
    rows = get_recent_security_events(limit)
    return {"count": len(rows), "events": rows}


@app.get("/incidents", tags=["Incidents"])
def incidents(limit: int = Query(default=100, ge=1, le=200), status: str | None = None):
    if status is not None and status not in INCIDENT_STATUSES:
        raise HTTPException(status_code=422, detail="Invalid incident status")
    rows = list_incidents(limit, status)
    return {"count": len(rows), "incidents": rows}


@app.get("/incidents/export.csv", tags=["Incidents"])
def export_incidents():
    """Export the latest 200 incident summaries, with spreadsheet-safe text."""
    fields = ["id", "correlation_key", "status", "severity", "first_seen",
              "last_seen", "alert_count", "analyst_note", "updated_at"]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in list_incidents(200):
        writer.writerow({key: ("'" + str(row[key]) if isinstance(row[key], str)
                               and row[key].lstrip().startswith(("=", "+", "-", "@"))
                               else row[key]) for key in fields})
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=incidents.csv"})


@app.get("/incidents/{incident_id}", tags=["Incidents"])
def incident_detail(incident_id: int):
    result = get_incident(incident_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return result


@app.get("/incidents/{incident_id}/export.json", tags=["Incidents"])
def export_incident_case(incident_id: int):
    """Export the stored case and audit history for an analyst handover."""
    record = get_incident(incident_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return JSONResponse(
        {"format": "threat-desk-case-v1", "exported_at": datetime.now(timezone.utc).isoformat(),
         "scope": "Local analyst record; evidence is not proof of an intrusion",
         "incident": record},
        headers={"Content-Disposition": f'attachment; filename="incident-{incident_id}.json"',
                 "Cache-Control": "no-store"},
    )


@app.patch("/incidents/{incident_id}", tags=["Incidents"])
def change_incident(incident_id: int, request: IncidentUpdate):
    if request.status not in INCIDENT_STATUSES:
        raise HTTPException(status_code=422, detail="Invalid incident status")
    result = update_incident(incident_id, request.status, request.note)
    if result is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return result


@app.get("/evaluation/summary", tags=["Evaluation"])
def evaluation_summary():
    """Expose saved, bounded summary metrics for the local analyst console."""
    report_dir = ROOT / "reports"
    filenames = ["model_comparison.json", "error_audit.json",
                 "capture_holdout_friday_val_wednesday.json",
                 "capture_holdout_friday_val_wednesday_balanced.json"]
    result = {}
    for filename in filenames:
        path = report_dir / filename
        if path.exists():
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if filename == "model_comparison.json":
                    result["random_split"] = report.get("test", {})
                elif filename == "error_audit.json":
                    result["exact_feature_overlap"] = {
                        "rows": report.get("exact_feature_overlap_rows"),
                        "total": report.get("test_records"),
                    }
                else:
                    result[filename] = {
                        "test_day": report.get("test_day"),
                        "training_sampling": report.get("training_sampling"),
                        "training_class_counts": report.get("class_counts", {}).get("train"),
                        "test": {name: values.get("summary", {}) for name, values
                                 in report.get("test", {}).items()},
                    }
            except (OSError, ValueError, TypeError):
                continue
    return {"reports": result, "note": "Research evaluation; not a live deployment "
            "or evidence of reliable detection on unseen networks."}


@app.get("/evaluation/generalization", tags=["Evaluation"])
def generalization_dossier():
    """Serve the checked, derived report; no model is fitted on an API request."""
    path = ROOT / "reports" / "generalization_dossier.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Generalization dossier unavailable") from exc
    if report.get("schema_version") != 3:
        raise HTTPException(status_code=503, detail="Unsupported generalization dossier")
    return report


# Same-origin local console; mount after all API routes.
from src.drift_api import router as drift_router
app.include_router(drift_router)

app.mount("/console", StaticFiles(directory=ROOT / "web", html=True), name="console")

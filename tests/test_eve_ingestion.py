"""Recorded EVE alerts: validation, duplicate handling and incident evidence."""

import json

from fastapi.testclient import TestClient

from src import database
from src.api import app
from src.events import normalize_eve_alert

client = TestClient(app)


def sample_alert(timestamp="2026-12-07T10:00:00+00:00", flow_id=123):
    return {"timestamp": timestamp, "flow_id": flow_id,
            "event_type": "alert", "src_ip": "192.0.2.5", "dest_ip": "198.51.100.2",
            "proto": "TCP", "alert": {"signature_id": 1001,
            "signature": "Example recorded alert", "severity": 2}}


def send(lines):
    body = "\n".join(json.dumps(line) if isinstance(line, dict) else line
                     for line in lines) + "\n"
    return client.post("/events/ingest", content=body,
                       headers={"Content-Type": "application/x-ndjson"})


def test_replay_deduplication_and_incident_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "events.db")
    database.initialize_database()
    event = sample_alert()
    flow_record = {"timestamp": event["timestamp"], "event_type": "flow"}
    response = send([event, event, flow_record, {**event, "flow_id": 124},
                     {**event, "timestamp": "bad"}])
    assert response.status_code == 200
    result = response.json()
    assert (result["saved"], result["duplicates"], result["skipped"],
            result["failed"]) == (2, 1, 1, 1)
    incidents = client.get("/incidents").json()["incidents"]
    assert len(incidents) == 1
    assert incidents[0]["correlation_key"] == "source:192.0.2.5"
    assert incidents[0]["alert_count"] == 2
    detail = client.get(f"/incidents/{incidents[0]['id']}").json()
    assert len(detail["security_events"]) == 2
    assert detail["alerts"] == []
    assert client.get("/events").json()["count"] == 2
    client.patch(f"/incidents/{incidents[0]['id']}",
                 json={"status": "resolved", "note": "Reviewed recorded alerts"})
    next_event = sample_alert("2026-12-07T10:02:00+00:00", 125)
    assert send([next_event]).json()["saved"] == 1
    assert len(client.get("/incidents").json()["incidents"]) == 2


def test_alert_parser_rejects_invalid_fields_and_has_stable_key():
    first = normalize_eve_alert(sample_alert())
    assert first["event_key"] == normalize_eve_alert(sample_alert())["event_key"]
    assert len(first["event_key"]) == 64
    for invalid in (
        {**sample_alert(), "src_ip": "not-an-ip"},
        {**sample_alert(), "timestamp": "2026-12-07T10:00:00"},
        {**sample_alert(), "alert": {"signature": "x", "severity": 9}},
    ):
        try:
            normalize_eve_alert(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid EVE alert was accepted")


def test_eve_import_enforces_content_type_and_size():
    assert client.post("/events/ingest", json=sample_alert()).status_code == 415
    assert client.post("/events/ingest", content=b"x" * (2 * 1024 * 1024 + 1),
                       headers={"Content-Type": "application/x-ndjson"}).status_code == 413

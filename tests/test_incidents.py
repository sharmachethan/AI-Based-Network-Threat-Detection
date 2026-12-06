"""Exercise incident persistence and correlation without the large dataset/model."""

import sqlite3

import pytest

from src import database


@pytest.fixture
def isolated_database(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "incidents.db")
    database.initialize_database()
    return database


def record(db, flow, timestamp, risk="medium"):
    return db.save_prediction(flow, "attack", 1, 0.7, risk, "test-model", timestamp)


def test_correlates_same_key_and_preserves_audit(isolated_database):
    db = isolated_database
    first = record(db, "flow-1", "2026-10-19T10:00:00+00:00")
    second = record(db, "flow-2", "2026-10-19T10:10:00+00:00", "high")
    third = record(db, "flow-3", "2026-10-19T10:10:00+00:00")
    incident_id = db.correlate_prediction(first, "source:192.0.2.1", "2026-10-19T10:00:00+00:00", "medium")
    assert db.correlate_prediction(second, "source:192.0.2.1", "2026-10-19T10:10:00+00:00", "high") == incident_id
    assert db.correlate_prediction(second, "source:192.0.2.1", "2026-10-19T10:10:00+00:00", "high") == incident_id
    assert db.correlate_prediction(third, "source:192.0.2.2", "2026-10-19T10:10:00+00:00", "medium") != incident_id
    detail = db.get_incident(incident_id)
    assert detail["alert_count"] == 2
    assert detail["severity"] == "high"
    assert len(detail["alerts"]) == 2
    assert db.update_incident(incident_id, "investigating", "Reviewing flows")["status"] == "investigating"
    assert db.get_incident(incident_id)["audit"][0]["note"] == "Reviewing flows"
    assert len(db.list_incidents(status="open")) == 1


def test_window_and_resolved_incidents_do_not_absorb_new_alerts(isolated_database):
    db = isolated_database
    first = record(db, "early", "2026-10-19T10:00:00+00:00")
    later = record(db, "late", "2026-10-19T11:00:00+00:00")
    same_time = record(db, "another", "2026-10-19T11:01:00+00:00")
    old_id = db.correlate_prediction(first, "host-a", "2026-10-19T10:00:00+00:00", "medium")
    new_id = db.correlate_prediction(later, "host-a", "2026-10-19T11:00:00+00:00", "medium")
    assert new_id != old_id
    db.update_incident(new_id, "resolved", "Reviewed")
    assert db.correlate_prediction(same_time, "host-a", "2026-10-19T11:01:00+00:00", "medium") != new_id


def test_rejects_unlinked_and_benign_predictions(isolated_database):
    db = isolated_database
    with pytest.raises(ValueError):
        db.correlate_prediction(999, "host-a", "2026-10-19T10:00:00+00:00", "high")
    benign_id = db.save_prediction("benign", "benign", 0, 0.1, "low", "test", "2026-10-19T10:00:00+00:00")
    with pytest.raises(ValueError):
        db.correlate_prediction(benign_id, "host-a", "2026-10-19T10:00:00+00:00", "low")
    assert db.list_incidents() == []


def test_existing_prediction_schema_is_migrated(isolated_database):
    db = isolated_database
    with sqlite3.connect(db.DB_PATH) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"predictions", "incidents", "incident_alerts", "incident_audit"} <= tables

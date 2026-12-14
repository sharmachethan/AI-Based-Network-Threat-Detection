"""The same-origin console and saved metrics are available without a JS build."""

import json

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_console_serves_local_assets():
    html = client.get("/console/")
    assert html.status_code == 200
    assert "Threat Desk" in html.text
    assert '/console/app.js' in html.text
    assert "Data import" in html.text
    assert client.get("/console/app.js").status_code == 200
    assert client.get("/console/style.css").status_code == 200


def test_installable_shell_assets_and_activity_controls():
    html = client.get("/console/").text
    assert 'id="recent-predictions"' in html
    assert 'id="incident-search"' in html
    assert 'id="install-app"' in html
    manifest = json.loads(client.get("/console/manifest.webmanifest").text)
    assert manifest["start_url"] == "/console/"
    assert manifest["scope"] == "/console/"
    for icon in manifest["icons"]:
        response = client.get(icon["src"])
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/png")


def test_saved_evaluation_summary_exposes_protocol_distinction():
    response = client.get("/evaluation/summary")
    assert response.status_code == 200
    data = response.json()
    assert "random_split" in data["reports"]
    assert "hist_gradient_boosting" in data["reports"]["random_split"]
    assert "not a live deployment" in data["note"]


def test_generalization_exhibit_and_case_export(tmp_path, monkeypatch):
    from src import database

    dossier = client.get("/evaluation/generalization")
    assert dossier.status_code == 200
    assert dossier.json()["friday"]["attack_source_labels_absent_from_training"] == [
        "Bot", "DDoS", "PortScan"]
    assert dossier.json()["tuesday"]["attack_source_labels_absent_from_training"] == [
        "FTP-Patator", "SSH-Patator"]
    assert dossier.json()["thursday"]["validation_budget_fp_per_1000_benign"] == 10
    assert "generalization-content" in client.get("/console/").text

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "case.db")
    database.initialize_database()
    record_id = database.save_prediction("test-flow", "attack", 1, .9, "high", "fixture",
                                         "2026-10-19T10:00:00+00:00")
    incident_id = database.correlate_prediction(record_id, "source:192.0.2.5",
                                                "2026-10-19T10:00:00+00:00", "high")
    database.update_incident(incident_id, "investigating", "Checked source")
    exported = client.get(f"/incidents/{incident_id}/export.json")
    assert exported.status_code == 200
    assert exported.json()["format"] == "threat-desk-case-v1"
    assert exported.json()["incident"]["audit"][0]["note"] == "Checked source"
    assert exported.headers["cache-control"] == "no-store"
    assert client.get("/incidents/9999/export.json").status_code == 404

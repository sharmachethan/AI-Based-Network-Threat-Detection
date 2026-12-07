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

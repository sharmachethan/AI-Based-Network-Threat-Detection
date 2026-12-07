"""The same-origin console and saved metrics are available without a JS build."""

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


def test_saved_evaluation_summary_exposes_protocol_distinction():
    response = client.get("/evaluation/summary")
    assert response.status_code == 200
    data = response.json()
    assert "random_split" in data["reports"]
    assert "hist_gradient_boosting" in data["reports"]["random_split"]
    assert "not a live deployment" in data["note"]

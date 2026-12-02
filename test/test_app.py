from fastapi.testclient import TestClient

from server.app import app
from server.config import load_credentials


def test_health_and_metrics(credentials):
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["language"] == credentials["language"]

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert "count" in body["transcription"]
    assert "count" in body["reply"]


def test_index_served():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "WhisperASR" in response.text


def test_load_credentials_matches_file(credentials):
    loaded = load_credentials()
    assert loaded["port"] == credentials["port"]
    assert loaded["model"] == credentials["model"]


def test_websocket_ready_and_stop(sample_pcm16, credentials):
    client = TestClient(app)
    with client.websocket_connect("/ws/transcribe") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["language"] == credentials["language"]

        ws.send_json({"type": "config", "language": "en"})
        configured = ws.receive_json()
        assert configured["language"] == "en"

        # Inject a fake session transcribe by sending stop on empty buffer.
        ws.send_json({"type": "stop"})
        final = ws.receive_json()
        assert final["type"] == "final"

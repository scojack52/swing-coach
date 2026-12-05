import numpy as np
from fastapi.testclient import TestClient

from swingcoach.app import app
from swingcoach.video_io import read_video, write_mp4

client = TestClient(app)


def test_health_does_not_leak_the_key(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "super-secret-value")
    monkeypatch.setenv("XAI_MODEL", "grok-4.7")
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["grok_configured"] is True
    assert body["model"] == "grok-4.7"
    assert "super-secret-value" not in response.text


def test_health_without_a_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    response = client.get("/api/health")
    assert response.json()["grok_configured"] is False


def test_demo_endpoint_returns_frames_report_and_video():
    response = client.post(
        "/api/demo",
        data={"pattern": "steady", "handedness": "right", "use_grok": "false"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pose_source"] == "synthetic"
    assert body["report"]["source"] == "local"
    assert len(body["report"]["cues"]) == 3
    assert set(body["key_frames"]) == {"load", "stride", "contact", "finish"}
    assert body["overlay_video_base64"]
    assert body["metrics"]["values"]["stride_ratio"] is not None


def test_rejects_a_non_video_upload():
    response = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"handedness": "right", "view": "side", "use_grok": "false"},
    )
    assert response.status_code == 400
    assert "mp4" in response.json()["detail"]


def test_video_roundtrip(tmp_path):
    frames = [np.full((32, 48, 3), fill, dtype=np.uint8) for fill in (0, 80, 160)]
    path = tmp_path / "clip.mp4"
    write_mp4(path, frames, 10)
    read, _fps = read_video(path)
    assert len(read) >= 1
    assert read[0].shape[0] == 32
    assert read[0].shape[1] == 48


def test_page_loads():
    response = client.get("/")
    assert response.status_code == 200
    assert "Swing Coach" in response.text
    assert "Ask Grok" in response.text

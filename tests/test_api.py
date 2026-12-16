import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vision_mlops.service.app import create_app
from vision_mlops.service.settings import Settings
from vision_mlops.video import write_video

KEY = "test-key"


@pytest.fixture()
def client(tiny_model):
    app = create_app(Settings(model_path=tiny_model, api_keys=KEY))
    with TestClient(app) as c:
        yield c


def jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((128, 128, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_refuses_to_start_without_keys(tiny_model):
    with pytest.raises(RuntimeError):
        create_app(Settings(model_path=tiny_model, api_keys=""))


def test_health_is_open(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_detect_rejects_bad_key(client, headers):
    r = client.post("/v1/detect", files={"file": ("a.jpg", jpeg())}, headers=headers)
    assert r.status_code == 401


def test_detect(client):
    r = client.post("/v1/detect", files={"file": ("a.jpg", jpeg())}, headers={"X-API-Key": KEY})
    assert r.status_code == 200
    body = r.json()
    assert len(body["detections"]) == 2
    assert body["detections"][0]["score"] == pytest.approx(0.9)


def test_detect_rejects_non_image(client):
    r = client.post("/v1/detect", files={"file": ("a.jpg", b"nope")}, headers={"X-API-Key": KEY})
    assert r.status_code == 400


def test_track_video(client, tmp_path):
    path = tmp_path / "v.mp4"
    write_video([np.zeros((128, 128, 3), np.uint8)] * 10, str(path), fps=10)
    r = client.post(
        "/v1/track", files={"file": ("v.mp4", path.read_bytes())}, headers={"X-API-Key": KEY}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["frames"] == 10
    # the fixed model sees the same two persons every frame; only A (0.9) clears
    # ByteTrack's track activation threshold (0.7), B (0.6) never starts a track
    assert body["unique_tracks"] == 1


def test_metrics_record_latency_and_auth_failures(client):
    client.post("/v1/detect", files={"file": ("a.jpg", jpeg())}, headers={"X-API-Key": KEY})
    client.post("/v1/detect", files={"file": ("a.jpg", jpeg())})
    text = client.get("/metrics").text
    assert 'vision_stage_duration_seconds_count{stage="inference"}' in text
    assert "auth_failures_total" in text
    assert (
        'http_request_duration_seconds_bucket{le="0.005",method="POST",route="/v1/detect"' in text
    )

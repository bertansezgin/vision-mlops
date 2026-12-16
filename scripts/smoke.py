"""Smoke test against the running stack: health, auth, one detection, metrics."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("API_URL", "http://localhost:8000")


def api_key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("API_KEYS="):
            return line.split("=", 1)[1].split(",")[0].strip()
    raise SystemExit("API_KEYS missing from .env")


def post_image(path: Path, key: str | None) -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    )
    body = head.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{URL}/v1/detect", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def main() -> int:
    health = json.loads(urllib.request.urlopen(f"{URL}/health").read())
    print("health:", health)
    image = sorted((ROOT / "data/test/images").glob("*.jpg"))[0]
    status, _ = post_image(image, None)
    assert status == 401, f"expected 401 without key, got {status}"
    status, body = post_image(image, api_key())
    assert status == 200, status
    print(f"detect: {len(body['detections'])} persons, inference {body['inference_ms']:.1f} ms")
    metrics = urllib.request.urlopen(f"{URL}/metrics").read().decode()
    assert "vision_stage_duration_seconds_count" in metrics
    print("metrics: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

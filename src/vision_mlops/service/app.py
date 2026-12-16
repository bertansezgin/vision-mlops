"""FastAPI service: person detection on images, ByteTrack tracking on uploaded videos.

Auth: every /v1 route needs an `X-API-Key` header. /health and /metrics are open
(keep /metrics on an internal network).
"""

from __future__ import annotations

import os
import secrets
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from starlette.responses import Response

from vision_mlops.config import load_config
from vision_mlops.detector import Detector
from vision_mlops.service.model_loader import load_model_ref
from vision_mlops.service.settings import Settings
from vision_mlops.tracking import make_tracker, track_frames
from vision_mlops.video import read_frames, video_fps

LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5, 5, 10)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Request latency",
    ["route", "method", "status"],
    buckets=LATENCY_BUCKETS,
)
STAGE_LATENCY = Histogram(
    "vision_stage_duration_seconds",
    "Per-frame model stage latency",
    ["stage"],
    buckets=LATENCY_BUCKETS,
)
FRAMES = Counter("vision_frames_total", "Frames processed", ["endpoint"])
DETECTIONS = Counter("vision_detections_total", "Persons detected")
CONFIDENCE = Histogram(
    "vision_detection_confidence",
    "Confidence of returned detections (drift signal)",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
AUTH_FAILURES = Counter("auth_failures_total", "Rejected requests (missing or wrong API key)")
MODEL_INFO = Gauge("vision_model_info", "Loaded model", ["name", "version", "precision"])

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class Box(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    score: float


class DetectResponse(BaseModel):
    width: int
    height: int
    detections: list[Box]
    inference_ms: float


class TrackBox(Box):
    frame: int
    track_id: int


class TrackResponse(BaseModel):
    frames: int
    fps: float
    unique_tracks: int
    tracks: list[TrackBox]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    keys = settings.keys()
    if not keys:
        raise RuntimeError("API_KEYS is empty: refusing to start without authentication")
    cfg = load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ref = load_model_ref(settings.model_path, settings.model_uri)
        app.state.model = ref
        app.state.detector = Detector(
            ref.path, settings.conf_threshold, settings.iou_threshold, threads=settings.threads
        )
        MODEL_INFO.labels(ref.name, ref.version, ref.precision).set(1)
        yield

    app = FastAPI(title="vision-mlops", version="0.1.0", lifespan=lifespan)

    def require_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
        if key is None or not any(secrets.compare_digest(key, k) for k in keys):
            AUTH_FAILURES.inc()
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        REQUEST_LATENCY.labels(
            getattr(route, "path", "unmatched"), request.method, response.status_code
        ).observe(time.perf_counter() - start)
        return response

    async def read_upload(file: UploadFile) -> bytes:
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
        return data

    @app.get("/health")
    def health() -> dict:
        ref = app.state.model
        return {
            "status": "ok",
            "model": ref.name,
            "version": ref.version,
            "precision": ref.precision,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/detect", response_model=DetectResponse, dependencies=[Depends(require_key)])
    async def detect(file: Annotated[UploadFile, File()]) -> DetectResponse:
        data = await read_upload(file)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(400, "could not decode image")
        det = await run_in_threadpool(app.state.detector, image)
        for stage, sec in det.timings.items():
            STAGE_LATENCY.labels(stage).observe(sec)
        FRAMES.labels("detect").inc()
        DETECTIONS.inc(len(det))
        for s in det.scores:
            CONFIDENCE.observe(float(s))
        boxes = [
            Box(x0=b[0], y0=b[1], x1=b[2], y1=b[3], score=s)
            for b, s in zip(det.xyxy.tolist(), det.scores.tolist(), strict=True)
        ]
        return DetectResponse(
            width=image.shape[1],
            height=image.shape[0],
            detections=boxes,
            inference_ms=det.timings["inference"] * 1000,
        )

    @app.post("/v1/track", response_model=TrackResponse, dependencies=[Depends(require_key)])
    async def track(file: Annotated[UploadFile, File()]) -> TrackResponse:
        data = await read_upload(file)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            return await run_in_threadpool(_track_file, path)
        finally:
            os.unlink(path)

    def _track_file(path: str) -> TrackResponse:
        detector: Detector = app.state.detector
        try:
            fps = video_fps(path)
        except Exception as exc:  # ffmpeg could not open it
            raise HTTPException(400, "could not decode video") from exc
        n = 0

        def detect_frame(frame):
            nonlocal n
            n += 1
            det = detector(frame)
            for stage, sec in det.timings.items():
                STAGE_LATENCY.labels(stage).observe(sec)
            DETECTIONS.inc(len(det))
            return det.xyxy, det.scores

        tracks = track_frames(
            read_frames(path, settings.max_video_frames), detect_frame, make_tracker(cfg, fps)
        )
        FRAMES.labels("track").inc(n)
        return TrackResponse(
            frames=n,
            fps=fps,
            unique_tracks=len({t.track_id for t in tracks}),
            tracks=[
                TrackBox(
                    frame=t.frame,
                    track_id=t.track_id,
                    x0=t.xyxy[0],
                    y0=t.xyxy[1],
                    x1=t.xyxy[2],
                    y1=t.xyxy[3],
                    score=t.score,
                )
                for t in tracks
            ],
        )

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()

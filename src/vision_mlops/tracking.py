"""ByteTrack over detector output, plus MOT-format output for evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


@dataclass
class Track:
    frame: int  # 1-based
    track_id: int
    xyxy: tuple[float, float, float, float]
    score: float


def make_tracker(cfg: dict, fps: float = 30.0) -> ByteTrackTracker:
    t = cfg["tracking"]
    return ByteTrackTracker(
        lost_track_buffer=t["lost_track_buffer"],
        frame_rate=fps,
        track_activation_threshold=t["track_activation_threshold"],
        minimum_consecutive_frames=t["minimum_consecutive_frames"],
        minimum_iou_threshold=t["minimum_iou_threshold"],
        high_conf_det_threshold=t["high_conf_det_threshold"],
    )


def track_frames(
    frames: Iterable[np.ndarray],
    detect: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    tracker: ByteTrackTracker,
) -> list[Track]:
    """detect(frame) -> (xyxy, scores). Returns confirmed tracks only."""
    out: list[Track] = []
    for i, frame in enumerate(frames, start=1):
        xyxy, scores = detect(frame)
        dets = sv.Detections(
            xyxy=np.asarray(xyxy, np.float32).reshape(-1, 4),
            confidence=np.asarray(scores, np.float32),
            class_id=np.zeros(len(scores), int),
        )
        tracked = tracker.update(dets)
        for box, tid, s in zip(tracked.xyxy, tracked.tracker_id, tracked.confidence, strict=True):
            if tid >= 0:
                out.append(Track(i, int(tid), tuple(map(float, box)), float(s)))
    return out


def to_mot_lines(tracks: list[Track]) -> list[str]:
    """MOTChallenge format: frame, id, x, y, w, h, conf, -1, -1, -1."""
    lines = []
    for t in tracks:
        x0, y0, x1, y1 = t.xyxy
        lines.append(
            f"{t.frame},{t.track_id + 1},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},"
            f"{t.score:.4f},-1,-1,-1"
        )
    return lines

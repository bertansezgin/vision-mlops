"""Track persons in a video file or RTSP stream: FFmpeg -> ONNX detector -> ByteTrack."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from vision_mlops.config import load_config
from vision_mlops.detector import Detector
from vision_mlops.tracking import make_tracker, to_mot_lines, track_frames
from vision_mlops.video import read_frames, video_fps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="video file path or rtsp:// URL")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="write tracks in MOTChallenge format")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    fps = 30.0 if args.source.startswith("rtsp://") else video_fps(args.source)
    det = Detector(args.model, 0.1, cfg["evaluation"]["iou_threshold"])
    start = time.perf_counter()
    n = 0

    def detect(frame):
        nonlocal n
        n += 1
        d = det(frame)
        return d.xyxy, d.scores

    tracks = track_frames(read_frames(args.source, args.max_frames), detect, make_tracker(cfg, fps))
    elapsed = time.perf_counter() - start
    if args.out:
        args.out.write_text("\n".join(to_mot_lines(tracks)) + "\n")
    ids = len({t.track_id for t in tracks})
    print(f"{n} frames, {ids} tracks, {n / elapsed:.1f} FPS")


if __name__ == "__main__":
    main()

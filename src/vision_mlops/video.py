"""Read frames from a video file or RTSP stream with FFmpeg (rawvideo pipe)."""

from __future__ import annotations

from collections.abc import Iterator

import imageio_ffmpeg
import numpy as np


def read_frames(source: str, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield BGR uint8 frames. RTSP sources are read over TCP."""
    input_params = ["-rtsp_transport", "tcp"] if source.startswith("rtsp://") else []
    gen = imageio_ffmpeg.read_frames(source, pix_fmt="bgr24", input_params=input_params)
    meta = next(gen)
    w, h = meta["size"]
    try:
        for i, raw in enumerate(gen):
            if max_frames is not None and i >= max_frames:
                break
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    finally:
        gen.close()


def video_fps(source: str) -> float:
    gen = imageio_ffmpeg.read_frames(source)
    meta = next(gen)
    gen.close()
    return float(meta.get("fps") or 30.0)


def write_video(frames: list[np.ndarray] | Iterator[np.ndarray], path: str, fps: float) -> None:
    """Encode BGR frames to H.264 MP4."""
    writer = None
    for frame in frames:
        if writer is None:
            h, w = frame.shape[:2]
            writer = imageio_ffmpeg.write_frames(
                path, (w, h), fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=1
            )
            writer.send(None)
        writer.send(np.ascontiguousarray(frame))
    if writer is not None:
        writer.close()

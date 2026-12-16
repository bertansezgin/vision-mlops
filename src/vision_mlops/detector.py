"""ONNX Runtime person detector (no PyTorch needed at serving time).

Works with Ultralytics YOLO ONNX exports: output (1, 4 + num_classes, anchors),
boxes as (cx, cy, w, h) in letterboxed input pixels.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32, original image pixels
    scores: np.ndarray  # (N,) float32
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage

    def __len__(self) -> int:
        return len(self.scores)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to size x size (Ultralytics style, pad value 114)."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) / 2, (size - nh) / 2
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = resized
    return out, scale, (left, top)


def preprocess(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    boxed, scale, pad = letterbox(image_bgr, size)
    blob = boxed[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(blob), scale, pad


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices, highest score first."""
    order = scores.argsort()[::-1]
    x0, y0, x1, y1 = boxes.T
    areas = (x1 - x0) * (y1 - y0)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix0 = np.maximum(x0[i], x0[rest])
        iy0 = np.maximum(y0[i], y0[rest])
        ix1 = np.minimum(x1[i], x1[rest])
        iy1 = np.minimum(y1[i], y1[rest])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def postprocess(
    output: np.ndarray,
    class_id: int,
    scale: float,
    pad: tuple[float, float],
    image_shape: tuple[int, int],
    conf_threshold: float,
    iou_threshold: float,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    pred = output[0].astype(np.float32)  # (4 + nc, anchors)
    scores = pred[4 + class_id]
    mask = scores > conf_threshold
    if not mask.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    cx, cy, w, h = pred[:4, mask]
    scores = scores[mask]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    if len(scores) > 30000:  # cap work before NMS
        top = scores.argsort()[::-1][:30000]
        boxes, scores = boxes[top], scores[top]
    keep = nms(boxes, scores, iou_threshold)[:max_det]
    boxes, scores = boxes[keep], scores[keep]
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= scale
    ih, iw = image_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, iw)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ih)
    return boxes.astype(np.float32), scores.astype(np.float32)


def _person_class(meta: dict[str, str]) -> int:
    names = meta.get("names")
    if not names:
        return 0
    mapping = ast.literal_eval(names)
    for idx, name in mapping.items():
        if name == "person":
            return int(idx)
    return 0


class Detector:
    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        threads: int | None = None,
        providers: list[str] | None = None,
    ) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=providers or ["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        self.imgsz = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        meta = self.session.get_modelmeta().custom_metadata_map
        self.class_id = _person_class(meta)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model_path = str(model_path)

    def infer(self, blob: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: blob.astype(self.input_dtype)})[0]

    def __call__(self, image_bgr: np.ndarray, conf_threshold: float | None = None) -> Detections:
        t0 = time.perf_counter()
        blob, scale, pad = preprocess(image_bgr, self.imgsz)
        t1 = time.perf_counter()
        out = self.infer(blob)
        t2 = time.perf_counter()
        boxes, scores = postprocess(
            out,
            self.class_id,
            scale,
            pad,
            image_bgr.shape[:2],
            self.conf_threshold if conf_threshold is None else conf_threshold,
            self.iou_threshold,
        )
        t3 = time.perf_counter()
        return Detections(
            boxes,
            scores,
            {"preprocess": t1 - t0, "inference": t2 - t1, "postprocess": t3 - t2},
        )

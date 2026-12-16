"""Score a detector on a COCO-style evaluation set (images/ + annotations.json)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from vision_mlops.config import load_config, resolve
from vision_mlops.detector import Detector


def coco_map(annotations: Path | dict, detections: list[dict]) -> dict[str, float]:
    """COCO mAP@0.5 and mAP@0.5:0.95. Ground truth with iscrowd=1 is ignored."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = (
            annotations
            if isinstance(annotations, dict)
            else json.loads(Path(annotations).read_text())
        )
        gt.createIndex()
        if not detections:
            return {"map50": 0.0, "map50_95": 0.0}
        dt = gt.loadRes(detections)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 300]  # crowded scenes: allow up to 300 boxes per frame
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"map50": float(ev.stats[1]), "map50_95": float(ev.stats[0])}


def run_detector(detector: Detector, eval_dir: Path, conf: float) -> tuple[list[dict], dict]:
    coco = json.loads((eval_dir / "annotations.json").read_text())
    detections: list[dict] = []
    timings: dict[str, list[float]] = {"preprocess": [], "inference": [], "postprocess": []}
    for img in coco["images"]:
        image = cv2.imread(str(eval_dir / "images" / img["file_name"]))
        if image is None:
            raise FileNotFoundError(eval_dir / "images" / img["file_name"])
        det = detector(image, conf_threshold=conf)
        for k, v in det.timings.items():
            timings[k].append(v)
        for (x0, y0, x1, y1), s in zip(det.xyxy, det.scores, strict=True):
            detections.append(
                {
                    "image_id": img["id"],
                    "category_id": 1,
                    "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                    "score": float(s),
                }
            )
    return detections, {k: np.asarray(v) for k, v in timings.items()}


def evaluate(model_path: Path, eval_dir: Path, cfg: dict, threads: int | None = None) -> dict:
    e = cfg["evaluation"]
    det = Detector(model_path, e["conf_threshold"], e["iou_threshold"], threads=threads)
    detections, _ = run_detector(det, eval_dir, e["conf_threshold"])
    return coco_map(eval_dir / "annotations.json", detections)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--data", type=Path, default=resolve("data/test"))
    ap.add_argument("--config")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.model, args.data, load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()

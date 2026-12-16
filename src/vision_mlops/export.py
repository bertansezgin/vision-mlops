"""Export the trained detector to ONNX in three precisions.

fp32: Ultralytics ONNX export
fp16: weights and activations converted to float16 (inputs/outputs stay float32)
int8: ONNX Runtime static quantization (QDQ, per-channel weights), calibrated on training frames
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import cv2
import onnx

from vision_mlops.config import load_config, resolve
from vision_mlops.detector import preprocess


def export_fp32(weights: str | Path, out: Path, imgsz: int, opset: int) -> Path:
    from ultralytics import YOLO

    exported = Path(
        YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=opset, simplify=True)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(exported, out)
    return out


def _copy_metadata(src: onnx.ModelProto, dst: onnx.ModelProto) -> None:
    existing = {p.key for p in dst.metadata_props}
    for p in src.metadata_props:
        if p.key not in existing:
            dst.metadata_props.add(key=p.key, value=p.value)


def export_fp16(fp32: Path, out: Path) -> Path:
    # ONNX Runtime's converter; onnxconverter-common breaks the Resize nodes of YOLO11
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(fp32)
    half = convert_float_to_float16(model, keep_io_types=True)
    _copy_metadata(model, half)
    onnx.save(half, out)
    return out


class FrameCalibration:
    """Feeds preprocessed training frames to the INT8 calibrator."""

    def __init__(self, images: list[Path], imgsz: int, input_name: str) -> None:
        self.images = iter(images)
        self.imgsz = imgsz
        self.input_name = input_name

    def get_next(self):
        path = next(self.images, None)
        if path is None:
            return None
        blob, _, _ = preprocess(cv2.imread(str(path)), self.imgsz)
        return {self.input_name: blob}

    def rewind(self) -> None:  # required by the CalibrationDataReader protocol
        pass


def head_decode_nodes(model: onnx.ModelProto) -> list[str]:
    """Nodes of the detection head that decode boxes and scores (DFL, concat, sigmoid).

    They stay in float: the final Concat joins box coordinates (0-640) with class scores
    (0-1), and one shared INT8 scale for both rounds every score to zero. Only the
    convolution branches (cv2.*, cv3.*) of the head are quantized.
    """
    out = model.graph.output[0].name
    producer = next(n for n in model.graph.node if out in n.output)
    head = re.match(r"(/model\.\d+/)", producer.name)
    if not head:
        return []
    prefix = head.group(1)
    branch = re.compile(re.escape(prefix) + r"cv[23]\.")
    return [
        n.name for n in model.graph.node if n.name.startswith(prefix) and not branch.match(n.name)
    ]


def export_int8(fp32: Path, out: Path, images: list[Path], imgsz: int) -> Path:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep = out.with_name(out.stem + "_prep.onnx")
    quant_pre_process(str(fp32), str(prep))
    model = onnx.load(fp32)
    input_name = model.graph.input[0].name
    exclude = head_decode_nodes(onnx.load(prep))
    quantize_static(
        str(prep),
        str(out),
        FrameCalibration(images, imgsz, input_name),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,  # S8S8: U8S8 saturates on x86 AVX2/AVX-512 without VNNI
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude,
    )
    prep.unlink()
    q = onnx.load(out)
    _copy_metadata(model, q)
    onnx.save(q, out)
    return out


def calibration_images(cfg: dict) -> list[Path]:
    images = sorted((resolve(cfg["data"]["yolo_dir"]) / "images" / "train").glob("*.jpg"))
    random.Random(0).shuffle(images)
    return images[: cfg["export"]["calibration_images"]]


def export_all(cfg: dict, weights: Path, out_dir: Path) -> dict[str, Path]:
    e = cfg["export"]
    fp32 = export_fp32(weights, out_dir / "fp32.onnx", e["imgsz"], e["opset"])
    fp16 = export_fp16(fp32, out_dir / "fp16.onnx")
    int8 = export_int8(fp32, out_dir / "int8.onnx", calibration_images(cfg), e["imgsz"])
    return {"fp32": fp32, "fp16": fp16, "int8": int8}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--weights", help="defaults to the last training run")
    args = ap.parse_args()
    cfg = load_config(args.config)
    weights = args.weights or json.loads(resolve("artifacts/last_run.json").read_text())["best_pt"]
    paths = export_all(cfg, Path(weights), resolve("artifacts/models"))
    # COCO-pretrained model, exported the same way, as the "before fine-tuning" baseline
    export_fp32(
        cfg["train"]["base_model"],
        resolve("artifacts/models/pretrained_fp32.onnx"),
        cfg["export"]["imgsz"],
        cfg["export"]["opset"],
    )
    print({k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()

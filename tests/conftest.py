"""Shared fixtures. A tiny ONNX model with a fixed YOLO-shaped output stands in for the
real detector, so API and post-processing tests run in CI without weights or data."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

IMGSZ = 64


def fixed_output() -> np.ndarray:
    """(1, 5, 4): cx, cy, w, h, person score for four anchors in 64x64 input space."""
    boxes = np.array(
        [
            [20, 20, 10, 20, 0.9],  # person A
            [21, 20, 10, 20, 0.8],  # overlaps A, removed by NMS
            [48, 40, 8, 16, 0.6],  # person B
            [10, 50, 4, 4, 0.1],  # below threshold
        ],
        dtype=np.float32,
    )
    return boxes.T[None]


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory) -> str:
    const = numpy_helper.from_array(fixed_output(), "pred")
    zero = numpy_helper.from_array(np.zeros((1,), np.float32), "zero")
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Add", ["pred", "z"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, IMGSZ, IMGSZ])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 4])],
        initializer=[const, zero],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, {"names": "{0: 'person'}"})
    onnx.checker.check_model(model)
    path = tmp_path_factory.mktemp("model") / "tiny.onnx"
    onnx.save(model, path)
    return str(path)

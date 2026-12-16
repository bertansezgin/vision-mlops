from vision_mlops.benchmark import choose
from vision_mlops.gate import check


def test_gate_threshold():
    assert check(0.80, 0.80, 0.01)
    assert check(0.791, 0.80, 0.01)
    assert not check(0.789, 0.80, 0.01)


def result(map50: float, p50: float) -> dict:
    return {"map50": map50, "inference_p50_ms": p50}


def test_choose_fastest_within_accuracy_budget():
    results = {"fp32": result(0.80, 50), "fp16": result(0.80, 45), "int8": result(0.795, 25)}
    assert choose(results, 0.01) == "int8"


def test_choose_rejects_compressed_model_that_loses_accuracy():
    results = {"fp32": result(0.80, 50), "fp16": result(0.80, 45), "int8": result(0.70, 25)}
    assert choose(results, 0.01) == "fp16"

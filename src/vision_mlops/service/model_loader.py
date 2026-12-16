"""Resolve the model the service runs: a local file or a version from the MLflow registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelRef:
    path: Path
    name: str
    version: str
    precision: str


def _find_onnx(directory: Path) -> Path:
    files = sorted(directory.rglob("*.onnx"))
    if not files:
        raise FileNotFoundError(f"no .onnx file under {directory}")
    return files[0]


def load_model_ref(model_path: str | None, model_uri: str | None) -> ModelRef:
    if model_path:
        p = Path(model_path)
        return ModelRef(p, p.stem, "local", "unknown")
    if not model_uri:
        raise ValueError("set MODEL_PATH or MODEL_URI")
    import mlflow
    from mlflow import MlflowClient

    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    name, version, precision = model_uri, "?", "unknown"
    if model_uri.startswith("models:/"):
        ref = model_uri.removeprefix("models:/")
        client = MlflowClient()
        if "@" in ref:
            name, alias = ref.split("@", 1)
            mv = client.get_model_version_by_alias(name, alias)
        else:
            name, ver = ref.split("/", 1)
            mv = client.get_model_version(name, ver)
        version = str(mv.version)
        precision = mv.tags.get("precision", "unknown")
    return ModelRef(_find_onnx(local), name, version, precision)

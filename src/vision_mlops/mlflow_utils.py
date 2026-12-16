from __future__ import annotations

import os
import re
import subprocess

from vision_mlops.config import ROOT


def setup(cfg: dict):
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    return mlflow


def clean_key(key: str) -> str:
    """MLflow metric names allow only [A-Za-z0-9_-. /]."""
    return re.sub(r"[^A-Za-z0-9_\-. /]", "", key.replace("(B)", ""))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"

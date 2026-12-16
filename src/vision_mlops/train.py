"""Fine-tune YOLO11n on MOT16 persons. Every run is logged to MLflow:
parameters, per-epoch metrics, weights and training curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from vision_mlops import mlflow_utils
from vision_mlops.config import load_config, resolve


def train(cfg: dict, epochs: int | None = None) -> dict:
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    yolo_settings.update({"mlflow": False})  # logging is done here, explicitly
    mlflow = mlflow_utils.setup(cfg)
    t, d = cfg["train"], cfg["data"]
    epochs = epochs or t["epochs"]
    data_yaml = resolve(d["yolo_dir"]) / "data.yaml"

    name = f"yolo11n-{t['optimizer']}-lr{t['lr0']}-freeze{t['freeze']}-{epochs}ep"
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"git_commit": mlflow_utils.git_commit(), "dataset": "MOT16"})
        mlflow.log_params({**{f"train.{k}": v for k, v in t.items()}, "train.epochs": epochs})
        mlflow.log_params({f"data.{k}": str(v) for k, v in d.items() if k != "url"})

        model = YOLO(t["base_model"])

        def log_epoch(trainer) -> None:
            metrics = dict(trainer.metrics)
            metrics.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
            metrics["lr"] = trainer.optimizer.param_groups[0]["lr"]
            mlflow.log_metrics(
                {mlflow_utils.clean_key(k): float(v) for k, v in metrics.items()},
                step=trainer.epoch + 1,
            )

        model.add_callback("on_fit_epoch_end", log_epoch)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=t["imgsz"],
            batch=t["batch"],
            device=t["device"],
            seed=t["seed"],
            workers=t["workers"],
            deterministic=True,
            optimizer=t["optimizer"],
            lr0=t["lr0"],
            freeze=t["freeze"] or None,
            project=str(resolve("runs")),
            name=run.info.run_id,
            exist_ok=True,
        )
        save_dir = Path(model.trainer.save_dir)
        best = save_dir / "weights" / "best.pt"
        mlflow.log_artifact(str(best), "weights")
        for name in ("results.csv", "args.yaml", "results.png", "BoxPR_curve.png"):
            if (save_dir / name).exists():
                mlflow.log_artifact(str(save_dir / name), "training")
        info = {"run_id": run.info.run_id, "best_pt": str(best)}

    out = resolve("artifacts/last_run.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--epochs", type=int, help="override for quick runs")
    ap.add_argument("--set", nargs="*", default=[], help="train.KEY=VALUE overrides")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        cfg["train"][key] = yaml.safe_load(value)
    train(cfg, args.epochs)


if __name__ == "__main__":
    main()

"""Pick the training run to ship, on the validation sequence only (never the test sequence).

Downloads each run's weights from MLflow, exports them to ONNX, scores them with the same
COCO evaluation as the benchmark, logs the score back to the run, and compares against the
COCO-pretrained model. The winner becomes artifacts/last_run.json for export/benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision_mlops import mlflow_utils
from vision_mlops.benchmark import update_readme
from vision_mlops.config import load_config, resolve
from vision_mlops.evaluate import evaluate
from vision_mlops.export import export_fp32


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mlflow = mlflow_utils.setup(cfg)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(cfg["mlflow"]["experiment"])
    runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'")
    val = resolve("data/val_eval")
    out_dir = resolve("artifacts/selection")
    e = cfg["export"]

    rows = []
    pretrained = out_dir / "pretrained.onnx"
    if not pretrained.exists():
        export_fp32(cfg["train"]["base_model"], pretrained, e["imgsz"], e["opset"])
    rows.append(
        {
            "candidate": "COCO-pretrained (no fine-tuning)",
            "run_id": None,
            **evaluate(pretrained, val, cfg, threads=cfg["benchmark"]["threads"]),
        }
    )
    for run in runs:
        rid = run.info.run_id
        local = Path(
            mlflow.artifacts.download_artifacts(
                run_id=rid, artifact_path="weights/best.pt", dst_path=str(out_dir / rid)
            )
        )
        onnx_path = out_dir / rid / "fp32.onnx"
        if not onnx_path.exists():
            export_fp32(local, onnx_path, e["imgsz"], e["opset"])
        score = evaluate(onnx_path, val, cfg, threads=cfg["benchmark"]["threads"])
        with mlflow.start_run(run_id=rid):
            mlflow.log_metrics({f"val_coco.{k}": v for k, v in score.items()})
        rows.append({"candidate": run.info.run_name, "run_id": rid, "best_pt": str(local), **score})

    trained = [r for r in rows if r["run_id"]]
    best = max(trained, key=lambda r: r["map50"])
    resolve("artifacts/last_run.json").write_text(
        json.dumps({"run_id": best["run_id"], "best_pt": best["best_pt"]}, indent=2)
    )
    lines = [
        f"Validation sequence {', '.join(cfg['data']['val_seqs'])} "
        f"(every {cfg['data']['val_stride']}th frame), ONNX FP32. Selection metric: mAP50.",
        "",
        "| Candidate | mAP50 | mAP50-95 |",
        "|---|---|---|",
    ]
    for r in rows:
        mark = " **(selected)**" if r is best else ""
        lines.append(f"| {r['candidate']}{mark} | {r['map50']:.3f} | {r['map50_95']:.3f} |")
    table = "\n".join(lines) + "\n"
    resolve("results").mkdir(exist_ok=True)
    (resolve("results") / "model_selection.md").write_text(table)
    update_readme(table, "SELECTION")
    print(table)


if __name__ == "__main__":
    main()

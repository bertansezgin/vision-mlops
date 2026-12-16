"""Reproducible measurement: accuracy and latency of every model format on the held-out
sequence, ByteTrack tracking quality, then registration of the chosen model in MLflow.

Writes results/benchmark.json, results/benchmark.md, metrics/gate_baseline.json and
updates the table in README.md. Every number in the README comes from this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from vision_mlops.config import ROOT, load_config, resolve
from vision_mlops.data import read_seqinfo
from vision_mlops.detector import Detector
from vision_mlops.evaluate import coco_map, run_detector
from vision_mlops.tracking import make_tracker, to_mot_lines, track_frames
from vision_mlops.video import read_frames, write_video

VARIANTS = {
    "pretrained_fp32": "COCO-pretrained YOLO11n, FP32 (before fine-tuning)",
    "fp32": "Fine-tuned, FP32",
    "fp16": "Fine-tuned, FP16",
    "int8": "Fine-tuned, INT8 (static, QDQ)",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware() -> str:
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
    except Exception:
        cpu = platform.processor() or platform.machine()
    return f"{cpu.strip()}, {platform.system()} {platform.machine()}"


def pct(values: np.ndarray, q: float) -> float:
    return round(float(np.percentile(values, q)) * 1000, 2)


def accuracy(path: Path, eval_dir: Path, cfg: dict) -> dict:
    """Low confidence threshold: mAP needs the full precision-recall curve."""
    e, b = cfg["evaluation"], cfg["benchmark"]
    det = Detector(path, e["conf_threshold"], e["iou_threshold"], threads=b["threads"])
    detections, _ = run_detector(det, eval_dir, e["conf_threshold"])
    acc = coco_map(eval_dir / "annotations.json", detections)
    return {
        "map50": round(acc["map50"], 4),
        "map50_95": round(acc["map50_95"], 4),
        "size_mb": round(path.stat().st_size / 1e6, 2),
    }


def latency(paths: dict[str, Path], eval_dir: Path, cfg: dict) -> dict[str, dict]:
    """Serving threshold. Models are measured in turn over several rounds and the timings
    pooled, so background load or CPU clock changes hit every model alike instead of
    whichever model happens to run first."""
    import cv2

    e, b = cfg["evaluation"], cfg["benchmark"]
    dets = {
        k: Detector(p, e["serve_conf_threshold"], e["iou_threshold"], threads=b["threads"])
        for k, p in paths.items()
    }
    warm = cv2.imread(str(next((eval_dir / "images").glob("*.jpg"))))
    timings: dict[str, dict[str, list[np.ndarray]]] = {k: {} for k in paths}
    for _ in range(b["rounds"]):
        for k, det in dets.items():
            for _ in range(b["warmup"]):
                det(warm)
            _, t = run_detector(det, eval_dir, e["serve_conf_threshold"])
            for stage, values in t.items():
                timings[k].setdefault(stage, []).append(values)
    out = {}
    for k, t in timings.items():
        inference = np.concatenate(t["inference"])
        total = inference + np.concatenate(t["preprocess"]) + np.concatenate(t["postprocess"])
        out[k] = {
            "inference_p50_ms": pct(inference, 50),
            "inference_p95_ms": pct(inference, 95),
            "end_to_end_p50_ms": pct(total, 50),
            "end_to_end_p95_ms": pct(total, 95),
            "frames": int(len(total) // b["rounds"]),
            "rounds": b["rounds"],
        }
    return out


def choose(results: dict, max_drop: float) -> str:
    """Fastest fine-tuned model whose mAP50 is within max_drop of FP32."""
    ref = results["fp32"]["map50"]
    ok = [k for k in ("fp32", "fp16", "int8") if results[k]["map50"] >= ref - max_drop]
    return min(ok, key=lambda k: results[k]["inference_p50_ms"])


def sequence_video(cfg: dict) -> tuple[Path, Path, float]:
    """Encode the held-out sequence to H.264 so tracking reads it through FFmpeg."""
    seq = cfg["data"]["test_seqs"][0]
    seq_dir = resolve(cfg["data"]["raw_dir"]) / "train" / seq
    info = read_seqinfo(seq_dir)
    video = resolve(f"artifacts/{seq}.mp4")
    if not video.exists():
        import cv2

        frames = sorted((seq_dir / str(info["img_dir"])).glob(f"*{info['img_ext']}"))
        write_video((cv2.imread(str(f)) for f in frames), str(video), float(info["fps"]))
    return video, seq_dir / "gt" / "gt.txt", float(info["fps"])


def measure_tracking(path: Path, cfg: dict, name: str) -> dict:
    from trackers.eval import evaluate_mot_sequence

    video, gt, fps = sequence_video(cfg)
    det = Detector(
        path, 0.1, cfg["evaluation"]["iou_threshold"], threads=cfg["benchmark"]["threads"]
    )
    start = time.perf_counter()
    frames = list(read_frames(str(video)))
    tracks = track_frames(
        frames, lambda f: (lambda d: (d.xyxy, d.scores))(det(f)), make_tracker(cfg, fps)
    )
    elapsed = time.perf_counter() - start
    out = resolve(f"results/tracks/{name}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(to_mot_lines(tracks)) + "\n")
    r = evaluate_mot_sequence(gt, out, metrics=["CLEAR", "HOTA", "Identity"], class_config="mot17")
    return {
        "mota": round(float(r.CLEAR.MOTA), 4),
        "idf1": round(float(r.Identity.IDF1), 4),
        "hota": round(float(r.HOTA.HOTA), 4),
        "id_switches": int(r.CLEAR.IDSW),
        "frames": len(frames),
        "pipeline_fps": round(len(frames) / elapsed, 1),
    }


def register(cfg: dict, served: str, path: Path, results: dict, tracking: dict) -> dict:
    import mlflow
    import onnx

    from vision_mlops import mlflow_utils

    mlflow_utils.setup(cfg)
    run_id = json.loads(resolve("artifacts/last_run.json").read_text())["run_id"]
    m = cfg["mlflow"]
    with mlflow.start_run(run_id=run_id):
        for variant, r in results.items():
            mlflow.log_metrics(
                {f"test.{variant}.{k}": v for k, v in r.items() if k not in ("frames", "rounds")}
            )
        for variant, r in tracking.items():
            mlflow.log_metrics({f"tracking.{variant}.{k}": v for k, v in r.items()})
        for variant in ("fp32", "fp16", "int8"):
            mlflow.log_artifact(str(path.parent / f"{variant}.onnx"), "onnx")
        mlflow.log_artifact(str(resolve("results/benchmark.json")), "results")
        client = mlflow.MlflowClient()
        digest = sha256(path)
        existing = [
            v
            for v in client.search_model_versions(f"name='{m['model_name']}'")
            if v.tags.get("sha256") == digest
        ]
        if existing:  # same file measured again: no new registry version
            version = str(existing[0].version)
        else:
            info = mlflow.onnx.log_model(
                onnx.load(path), name=f"onnx-{served}", registered_model_name=m["model_name"]
            )
            version = str(info.registered_model_version)
    client.set_model_version_tag(m["model_name"], version, "precision", served)
    client.set_model_version_tag(m["model_name"], version, "map50", str(results[served]["map50"]))
    client.set_model_version_tag(m["model_name"], version, "sha256", digest)
    client.set_registered_model_alias(m["model_name"], m["alias"], version)
    return {
        "model_name": m["model_name"],
        "version": version,
        "alias": m["alias"],
        "run_id": run_id,
    }


def markdown(report: dict) -> str:
    r, served = report["detection"], report["served"]
    lines = [
        f"Held-out sequence {report['test_sequence']} ({r['fp32']['frames']} frames), "
        f"{report['hardware']}, ONNX Runtime {report['onnxruntime']} CPU, "
        f"{report['threads']} threads. Latency: every test frame in each of "
        f"{r['fp32']['rounds']} rounds, models measured in turn after warm-up, timings pooled; "
        "end-to-end = resize/pad + inference + NMS.",
        "",
        "| Model | mAP50 | mAP50-95 | Inference p50 / p95 (ms) "
        "| End-to-end p50 / p95 (ms) | Size (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in VARIANTS.items():
        x = r[k]
        mark = " **(served)**" if k == served else ""
        lines.append(
            f"| {label}{mark} | {x['map50']:.3f} | {x['map50_95']:.3f} | "
            f"{x['inference_p50_ms']:.1f} / {x['inference_p95_ms']:.1f} | "
            f"{x['end_to_end_p50_ms']:.1f} / {x['end_to_end_p95_ms']:.1f} | {x['size_mb']:.1f} |"
        )
    lines += [
        "",
        f"Tracking: video file decoded with FFmpeg, ByteTrack, scored with the MOT17 protocol "
        f"(CLEAR, Identity, HOTA) on {report['test_sequence']}.",
        "",
        "| Detector | MOTA | IDF1 | HOTA | ID switches | Pipeline FPS |",
        "|---|---|---|---|---|---|",
    ]
    for k, x in report["tracking"].items():
        lines.append(
            f"| {VARIANTS[k]} | {x['mota']:.3f} | {x['idf1']:.3f} | {x['hota']:.3f} | "
            f"{x['id_switches']} | {x['pipeline_fps']:.1f} |"
        )
    reg = report.get("registry")
    if reg:
        lines += [
            "",
            f"Served: `models:/{reg['model_name']}@{reg['alias']}` "
            f"(version {reg['version']}, {served}).",
        ]
    return "\n".join(lines) + "\n"


def update_readme(table: str, marker: str = "BENCHMARK") -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        readme.write_text(f"{head}{start}\n{table}{end}{tail}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    models = resolve("artifacts/models")
    test_dir, gate_dir = resolve("data/test"), resolve("data/gate")

    paths = {v: models / f"{v}.onnx" for v in VARIANTS}
    detection = {}
    for variant, path in paths.items():
        print(f"accuracy {variant} ...", flush=True)
        detection[variant] = accuracy(path, test_dir, cfg)
    print(f"latency, {cfg['benchmark']['rounds']} interleaved rounds ...", flush=True)
    for variant, lat in latency(paths, test_dir, cfg).items():
        detection[variant].update(lat)
        print(variant, json.dumps(detection[variant]), flush=True)
    served = choose(detection, cfg["evaluation"]["max_accuracy_drop"])

    tracking = {}
    for variant in ("pretrained_fp32", served):
        print(f"tracking with {variant} ...", flush=True)
        tracking[variant] = measure_tracking(models / f"{variant}.onnx", cfg, variant)
        print(json.dumps(tracking[variant]), flush=True)

    report = {
        "test_sequence": cfg["data"]["test_seqs"][0],
        "hardware": hardware(),
        "onnxruntime": ort.__version__,
        "threads": cfg["benchmark"]["threads"],
        "detection": detection,
        "tracking": tracking,
        "served": served,
    }
    results = resolve("results")
    results.mkdir(exist_ok=True)
    (results / "benchmark.json").write_text(json.dumps(report, indent=2))

    # gate baseline: the served model on the small gate set that CI downloads
    e = cfg["evaluation"]
    gate_det = Detector(models / f"{served}.onnx", e["conf_threshold"], e["iou_threshold"])
    gate_dets, _ = run_detector(gate_det, gate_dir, e["conf_threshold"])
    gate = coco_map(gate_dir / "annotations.json", gate_dets)
    baseline = {
        "model": f"{served}.onnx",
        "sha256": sha256(models / f"{served}.onnx"),
        "map50": round(gate["map50"], 4),
        "map50_95": round(gate["map50_95"], 4),
        "tolerance": cfg["gate"]["tolerance"],
    }
    resolve("metrics").mkdir(exist_ok=True)
    resolve("metrics/gate_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")

    if not args.no_register:
        report["registry"] = register(cfg, served, models / f"{served}.onnx", detection, tracking)
        (results / "benchmark.json").write_text(json.dumps(report, indent=2))
    table = markdown(report)
    (results / "benchmark.md").write_text(table)
    update_readme(table)
    print(table)


if __name__ == "__main__":
    main()

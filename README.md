# vision-mlops

A small, end-to-end MLOps pipeline for a video person detector:

- **Training:** YOLO11n (PyTorch, Ultralytics) fine-tuned on MOT16 street-camera video.
- **Experiment tracking and registry:** every run is logged to MLflow, and the served model is a registered version picked by its alias.
- **Compression:** the model is exported to ONNX at FP32, FP16 and INT8, and all three are measured on the same held-out sequence.
- **Video and tracking:** FFmpeg decodes the video (a file or an RTSP stream) and ByteTrack follows each person across frames.
- **Serving:** a FastAPI service protected by an API key, packaged in Docker, with Prometheus latency metrics.
- **CI/CD:** GitHub Actions runs the tests, an evaluation gate that fails when accuracy drops, and an image build with a container smoke test.

## Results

All numbers below are written by `python -m vision_mlops.benchmark` (`make benchmark`); the
same run writes `results/benchmark.json`.

<!-- BENCHMARK:START -->
Held-out sequence MOT16-09 (525 frames), Apple M3, Darwin arm64, ONNX Runtime 1.32.0 CPU, 4 threads. Latency: every test frame in each of 3 rounds, models measured in turn after warm-up, timings pooled; end-to-end = resize/pad + inference + NMS.

| Model | mAP50 | mAP50-95 | Inference p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Size (MB) |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.899 | 0.548 | 31.0 / 31.9 | 33.3 / 34.3 | 10.7 |
| Fine-tuned, FP32 | 0.884 | 0.556 | 31.0 / 33.0 | 33.2 / 35.4 | 10.7 |
| Fine-tuned, FP16 | 0.884 | 0.556 | 29.8 / 30.4 | 32.0 / 32.8 | 5.4 |
| Fine-tuned, INT8 (static, QDQ) **(served)** | 0.884 | 0.550 | 15.4 / 16.2 | 17.6 / 18.4 | 3.3 |

Tracking: video file decoded with FFmpeg, ByteTrack, scored with the MOT17 protocol (CLEAR, Identity, HOTA) on MOT16-09.

| Detector | MOTA | IDF1 | HOTA | ID switches | Pipeline FPS |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.502 | 0.477 | 0.386 | 59 | 25.3 |
| Fine-tuned, INT8 (static, QDQ) | 0.495 | 0.441 | 0.367 | 72 | 44.6 |

Served: `models:/person-detector@champion` (version 2, int8).
<!-- BENCHMARK:END -->

**What the numbers say**

- **INT8 is the served model.** Static INT8 quantization keeps mAP50 at the FP32 level and roughly halves CPU inference time. It also lifts the full FFmpeg → detector → ByteTrack pipeline from 25 to 45 FPS (the pretrained FP32 row against the INT8 row).
- **The CI gate caught a platform-specific accuracy loss.** The first INT8 model used UINT8 activations (U8S8). It scored mAP50 0.887 on the Mac (ARM) but 0.833 on the x86 GitHub runner, where U8S8 saturates on AVX2/AVX-512 CPUs without VNNI. Switching to INT8 activations (S8S8, ONNX Runtime's recommended default) gives 0.887 on ARM and 0.889 on x86.
- **The first INT8 export scored mAP50 0.0.** The head's final Concat joins box coordinates (0–640) and scores (0–1) under one INT8 scale. Keeping that decoding step in float fixed it (`export.head_decode_nodes`).
- **FP16 brings no speed-up on this CPU.** It halves the file size but runs at the FP32 speed.
- **Fine-tuning on MOT16 is not a clear gain over the COCO-pretrained model.**
  - On the held-out sequence it gives 0.015 less mAP50 and 0.008 more mAP50-95, and slightly worse tracking.
  - On validation the order of the two metrics is reversed.
  - A second run with a frozen backbone and a lower learning rate did not beat it (table below).
  - The pipeline still serves the fine-tuned model, because the selection rule decides on validation mAP50, never on the test sequence.

### Model selection

`python -m vision_mlops.select_model` (`make select`) scores every finished MLflow run, plus the COCO-pretrained model, on the validation sequence. It logs `val_coco.*` back to each run and hands the winner to export.

<!-- SELECTION:START -->
Validation sequence MOT16-02 (every 5th frame), ONNX FP32. Selection metric: mAP50.

| Candidate | mAP50 | mAP50-95 |
|---|---|---|
| COCO-pretrained (no fine-tuning) | 0.655 | 0.359 |
| yolo11n-AdamW-lr0.001-freeze10-20ep | 0.639 | 0.329 |
| yolo11n-mot16-20ep **(selected)** | 0.668 | 0.321 |
<!-- SELECTION:END -->

## Architecture

```mermaid
flowchart LR
  subgraph Train["Training (host, PyTorch)"]
    D[MOT16 download<br/>+ YOLO / COCO conversion] --> T[YOLO11n fine-tune]
    T --> X[ONNX export<br/>FP32 / FP16 / INT8]
    X --> B[benchmark.py<br/>mAP, p50/p95 latency,<br/>MOTA / IDF1 / HOTA]
  end
  T -- params, epoch metrics, weights --> M[(MLflow tracking<br/>+ model registry)]
  B -- metrics, ONNX files,<br/>register + alias champion --> M
  subgraph Serve["Serving (Docker, ONNX Runtime)"]
    A[FastAPI<br/>X-API-Key auth] --> R[Detector<br/>ONNX Runtime]
    A --> F[FFmpeg reader] --> R --> K[ByteTrack]
  end
  M -- models:/person-detector@champion --> A
  P[Prometheus] -- scrape /metrics --> A
  subgraph CI["GitHub Actions"]
    C1[ruff + pytest] --> C2[evaluation gate<br/>mAP50 vs baseline]
    C1 --> C3[image build<br/>+ container smoke test]
  end
```

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Docker, about 5 GB of free disk.

```bash
make all
```

This runs, in order:

1. `setup`: installs the dependencies and writes a random API key to `.env`.
2. `mlflow`: starts the tracking server and model registry on `localhost:5050`.
3. `data`: downloads MOT16 (1.9 GB) and builds the training data and evaluation sets.
4. `train`: fine-tunes the model and logs the run to MLflow.
5. `export`: writes the ONNX FP32, FP16 and INT8 models, plus the COCO-pretrained baseline.
6. `benchmark`: measures accuracy, latency and tracking, registers the chosen model, sets the `champion` alias and rewrites the table above.
7. `serve`: starts the API (`localhost:8000`) and Prometheus (`localhost:9090`) with Docker Compose.
8. `smoke`: checks the running API for health, rejection without a key, one detection and the metrics.

Calling the API:

```bash
source .env
curl -H "X-API-Key: ${API_KEYS%%,*}" -F file=@frame.jpg localhost:8000/v1/detect
curl -H "X-API-Key: ${API_KEYS%%,*}" -F file=@clip.mp4  localhost:8000/v1/track
```

Tracking a stream or file from the command line, without the API:

```bash
uv run python -m vision_mlops.track rtsp://camera/stream --model artifacts/models/int8.onnx
```

## How it works

**Data.** MOT16 training sequences only, because the test split has no public labels.

| Split | Sequences | Frames used |
|---|---|---|
| Train | MOT16-04, -05, -10, -11, -13 | every 3rd frame |
| Validation | MOT16-02 | every 5th frame |
| Test (held out) | MOT16-09, a static street camera | all 525 frames |

Training targets are visible pedestrians and static persons. In evaluation:

- Only visible pedestrians count as ground truth (class 1, visibility ≥ 0.25).
- Hidden pedestrians, static persons, people on vehicles, distractors and reflections are marked as ignore regions (`iscrowd`): a detection there is neither a hit nor a false positive.
- Scoring is COCO mAP (pycocotools), with up to 300 detections per frame.

**Experiment tracking.** `train.py` turns off Ultralytics' built-in MLflow hook and logs to MLflow itself:

- every configuration value as a parameter, plus the git commit as a tag;
- metrics per epoch: losses, precision, recall, mAP, learning rate;
- the best weights and the training curves.

`benchmark.py` then reopens the same run and adds:

- the test-set metrics of every model format;
- the tracking metrics;
- the ONNX files.

**Model registry.** The served model is chosen by a rule in `configs/pipeline.yaml`: the fastest fine-tuned format whose mAP50 is at most 0.01 below FP32.

That model is registered as a new version of `person-detector`, and the `champion` alias is moved to it. The version is tagged with its precision, mAP50 and sha256.

The service resolves `models:/person-detector@champion` at startup. Promoting or rolling back a model means moving the alias; the image does not change.

**Compression.**

- **FP32:** the Ultralytics ONNX export.
- **FP16:** converted with ONNX Runtime's float16 tool. Inputs and outputs stay FP32.
- **INT8:** ONNX Runtime static quantization (QDQ format): per-channel INT8 weights and INT8 activations (S8S8), MinMax calibration on 200 training frames.

All formats go through the same pre- and post-processing code (`detector.py`, numpy only), so the table compares models, not implementations.

**Tracking.** The held-out sequence is encoded to H.264 and read back through FFmpeg, so tracking runs on decoded video as a camera would deliver it.

Detections above 0.1 confidence go to ByteTrack (Roboflow `trackers`). The output is scored with the MOT17 protocol (CLEAR, Identity, HOTA), matching TrackEval.

**Service.**

| Route | Auth | What it does |
|---|---|---|
| `POST /v1/detect` | `X-API-Key` | One image in, person boxes out |
| `POST /v1/track` | `X-API-Key` | A video file in, ByteTrack tracks per frame out |
| `GET /health` | none | Model name, version and precision |
| `GET /metrics` | none | Prometheus metrics; keep this port internal |

Behaviour:

- **Fails closed:** it refuses to start without `API_KEYS`.
- **Key check:** keys are compared in constant time.
- **Upload limits:** uploads are size-limited, and video length is capped.
- **No remote sources:** the API never opens a URL or path taken from a request. RTSP is read only from the command line.

**Monitoring.** Prometheus metrics:

- `http_request_duration_seconds`, by route, method and status;
- `vision_stage_duration_seconds`, for preprocess, inference and postprocess;
- `vision_detections_total` and `vision_frames_total`;
- `vision_detection_confidence`, a histogram whose shift is a simple drift signal;
- `auth_failures_total`;
- `vision_model_info`, the version that is loaded.

Example query, p95 inference latency over the last 5 minutes:

```
histogram_quantile(0.95, sum(rate(vision_stage_duration_seconds_bucket{stage="inference"}[5m])) by (le))
```

**CI/CD** (`.github/workflows/ci.yml`):

1. **`test`:** ruff and pytest. The tests use a tiny generated ONNX model, so CI needs no weights and no GPU.
2. **`eval-gate`:**
   - downloads the served model and the gate set (every 5th frame of MOT16-09) from a GitHub release;
   - checks the model's sha256 against `metrics/gate_baseline.json`;
   - fails if mAP50 is more than 0.01 below the recorded baseline.

   A change to pre- or post-processing that costs accuracy therefore fails the build.
3. **`image`:** builds the serving image, then starts the container with the released model and checks health, the 401, one detection and the metrics.

## Releasing a model

After `make benchmark`, `metrics/gate_baseline.json` describes the new served model. Then:

```bash
make gate-assets
gh release create model-v1 artifacts/served.onnx artifacts/gate-set.tar.gz
```

If the release name changes, update `MODEL_RELEASE` in the workflow.

## Limits

- **CPU only.** Latency was measured with ONNX Runtime on a laptop CPU. There was no NVIDIA GPU, so TensorRT and DeepStream are not used.
- **One class.** MOT16 labels only people, so the model detects persons, not vehicles.
- **One test sequence.** The test set is a single sequence of 525 frames, and neighbouring frames are highly correlated. Treat small mAP differences with care.
- **Simple auth.** Static API keys from the environment; there is no user management and no key rotation.

## Licence and data

- **Code:** AGPL-3.0, because the project uses Ultralytics YOLO, which is AGPL-3.0.
- **Data:** MOT16 is © its authors, licensed CC BY-NC-SA 3.0, and is not included in this repository. The gate set in the GitHub release is a subset under the same licence.
- **Citation:** A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831, 2016.

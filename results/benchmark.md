Held-out sequence MOT16-09 (525 frames), Apple M3, Darwin arm64, ONNX Runtime 1.32.0 CPU, 4 threads. Latency: every test frame in each of 3 rounds, models measured in turn after warm-up, timings pooled; end-to-end = resize/pad + inference + NMS.

| Model | mAP50 | mAP50-95 | Inference p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Size (MB) |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.899 | 0.548 | 33.4 / 47.5 | 35.9 / 51.0 | 10.7 |
| Fine-tuned, FP32 | 0.884 | 0.556 | 37.0 / 67.4 | 39.9 / 72.3 | 10.7 |
| Fine-tuned, FP16 | 0.884 | 0.556 | 42.9 / 143.5 | 46.2 / 150.9 | 5.4 |
| Fine-tuned, INT8 (static, QDQ) **(served)** | 0.884 | 0.550 | 22.3 / 67.8 | 25.5 / 76.3 | 3.3 |

Tracking: video file decoded with FFmpeg, ByteTrack, scored with the MOT17 protocol (CLEAR, Identity, HOTA) on MOT16-09.

| Detector | MOTA | IDF1 | HOTA | ID switches | Pipeline FPS |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.502 | 0.477 | 0.386 | 59 | 25.7 |
| Fine-tuned, INT8 (static, QDQ) | 0.495 | 0.441 | 0.367 | 72 | 44.7 |

Served: `models:/person-detector@champion` (version 2, int8).

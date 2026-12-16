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

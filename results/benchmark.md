Held-out sequence MOT16-09 (525 frames), Apple M3, Darwin arm64, ONNX Runtime 1.32.0 CPU, 4 threads. Latency: every test frame once after warm-up; end-to-end = resize/pad + inference + NMS.

| Model | mAP50 | mAP50-95 | Inference p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Size (MB) |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.899 | 0.548 | 41.8 / 52.2 | 45.0 / 55.6 | 10.7 |
| Fine-tuned, FP32 | 0.884 | 0.556 | 42.3 / 66.2 | 45.5 / 69.4 | 10.7 |
| Fine-tuned, FP16 | 0.884 | 0.556 | 41.9 / 52.6 | 45.2 / 55.9 | 5.4 |
| Fine-tuned, INT8 (static, QDQ) **(served)** | 0.884 | 0.550 | 23.5 / 32.0 | 26.9 / 35.7 | 3.2 |

Tracking: video file decoded with FFmpeg, ByteTrack, scored with the MOT17 protocol (CLEAR, Identity, HOTA) on MOT16-09.

| Detector | MOTA | IDF1 | HOTA | ID switches | Pipeline FPS |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.502 | 0.477 | 0.386 | 59 | 17.2 |
| Fine-tuned, INT8 (static, QDQ) | 0.495 | 0.441 | 0.367 | 72 | 28.8 |

Served: `models:/person-detector@champion` (version 1, int8).

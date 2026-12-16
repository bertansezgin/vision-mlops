Held-out sequence MOT16-09 (525 frames), Apple M3, Darwin arm64, ONNX Runtime 1.32.0 CPU, 4 threads. Latency: every test frame once after warm-up; end-to-end = resize/pad + inference + NMS.

| Model | mAP50 | mAP50-95 | Inference p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Size (MB) |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.899 | -1.000 | 44.6 / 62.9 | 48.2 / 66.3 | 10.7 |
| Fine-tuned, FP32 | 0.884 | -1.000 | 42.6 / 55.4 | 45.9 / 58.8 | 10.7 |
| Fine-tuned, FP16 **(served)** | 0.884 | -1.000 | 40.2 / 44.3 | 43.4 / 48.2 | 5.4 |
| Fine-tuned, INT8 (static, QDQ) | 0.000 | 0.000 | 20.0 / 24.1 | 22.9 / 28.3 | 3.2 |

Tracking: video file decoded with FFmpeg, ByteTrack, scored with the MOT17 protocol (CLEAR, Identity, HOTA) on MOT16-09.

| Detector | MOTA | IDF1 | HOTA | ID switches | Pipeline FPS |
|---|---|---|---|---|---|
| COCO-pretrained YOLO11n, FP32 (before fine-tuning) | 0.502 | 0.477 | 0.386 | 59 | 17.2 |
| Fine-tuned, FP16 | 0.505 | 0.485 | 0.392 | 66 | 19.0 |

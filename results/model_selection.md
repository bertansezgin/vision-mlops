Validation sequence MOT16-02 (every 5th frame), ONNX FP32. Selection metric: mAP50.

| Candidate | mAP50 | mAP50-95 |
|---|---|---|
| COCO-pretrained (no fine-tuning) | 0.655 | 0.359 |
| yolo11n-AdamW-lr0.001-freeze10-20ep | 0.639 | 0.329 |
| yolo11n-mot16-20ep **(selected)** | 0.668 | 0.321 |

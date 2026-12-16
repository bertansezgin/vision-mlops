import numpy as np

from vision_mlops.detector import Detector, letterbox, nms


def test_letterbox_keeps_aspect_and_pads():
    img = np.zeros((100, 200, 3), np.uint8)
    out, scale, (left, top) = letterbox(img, 64)
    assert out.shape == (64, 64, 3)
    assert scale == 0.32
    assert left == 0 and top == 16
    assert (out[0] == 114).all()


def test_nms_drops_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [0, 2]


def test_detector_end_to_end(tiny_model):
    det = Detector(tiny_model, conf_threshold=0.25, iou_threshold=0.5)
    image = np.zeros((128, 128, 3), np.uint8)  # 2x the model input
    out = det(image)
    assert len(out) == 2
    assert np.allclose(out.scores, [0.9, 0.6])
    # person A: cx=20, cy=20, w=10, h=20 in 64px space -> x2 in 128px space
    assert np.allclose(out.xyxy[0], [30, 20, 50, 60])
    assert set(out.timings) == {"preprocess", "inference", "postprocess"}


def test_detector_maps_back_through_padding(tiny_model):
    det = Detector(tiny_model, conf_threshold=0.25, iou_threshold=0.5)
    out = det(np.zeros((64, 128, 3), np.uint8))  # scale 0.5, 16px top padding
    # A spans y 10..30 in input; minus 16px pad, / 0.5, clipped at the top edge
    assert np.allclose(out.xyxy[0], [30, 0, 50, 28])
    # B: cx=48, cy=40, w=8, h=16 -> x 44..52, y 32..48 -> (88, 32, 104, 64)
    assert np.allclose(out.xyxy[1], [88, 32, 104, 64])

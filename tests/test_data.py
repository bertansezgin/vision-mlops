import json

import cv2
import numpy as np
import pytest

from vision_mlops.data import build_eval_set, build_yolo_split, eval_boxes, training_boxes
from vision_mlops.evaluate import coco_map

# frame, id, x, y, w, h, flag, class, visibility
GT = np.array(
    [
        [1, 1, 10, 20, 30, 60, 1, 1, 1.0],  # pedestrian
        [1, 2, 100, 20, 30, 60, 1, 1, 0.1],  # pedestrian, mostly hidden -> ignored
        [1, 3, 150, 20, 30, 60, 0, 7, 1.0],  # static person -> trained on, ignored in eval
        [1, 4, 50, 50, 80, 40, 0, 3, 1.0],  # car -> not a person
        [2, 1, 12, 20, 30, 60, 1, 1, 1.0],
    ]
)


def test_training_boxes():
    boxes = training_boxes(GT, 1, 0.25)
    assert boxes.tolist() == [[10, 20, 30, 60], [150, 20, 30, 60]]


def test_eval_boxes_marks_ambiguous_as_ignored():
    boxes, ignore = eval_boxes(GT, 1, 0.25)
    assert boxes[:, 0].tolist() == [10, 100, 150]
    assert ignore.tolist() == [False, True, True]


@pytest.fixture()
def mot_seq(tmp_path):
    seq = tmp_path / "train" / "SEQ-01"
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=SEQ-01\nimDir=img1\nframeRate=30\nseqLength=2\n"
        "imWidth=200\nimHeight=100\nimExt=.jpg\n"
    )
    np.savetxt(seq / "gt" / "gt.txt", GT, delimiter=",", fmt="%g")
    for i in (1, 2):
        cv2.imwrite(str(seq / "img1" / f"{i:06d}.jpg"), np.zeros((100, 200, 3), np.uint8))
    return tmp_path / "train"


def test_yolo_split(mot_seq, tmp_path):
    out = tmp_path / "yolo"
    assert build_yolo_split(mot_seq, ["SEQ-01"], 1, out, "train", 0.25) == 2
    lines = (out / "labels" / "train" / "SEQ-01_000001.txt").read_text().split("\n")
    # pedestrian at x 10..40, y 20..80 in a 200x100 image
    assert lines[0] == "0 0.125000 0.500000 0.150000 0.600000"
    # static person at x 150..180 is clipped to the image width
    assert lines[1].startswith("0 0.825000")


def test_eval_set_and_perfect_score(mot_seq, tmp_path):
    out = tmp_path / "eval"
    coco = build_eval_set(mot_seq, ["SEQ-01"], 1, out, 0.25, copy=True)
    assert len(coco["images"]) == 2
    assert (out / "images" / "SEQ-01_000002.jpg").exists()
    counted = [
        a
        for a in json.loads((out / "annotations.json").read_text())["annotations"]
        if not a["iscrowd"]
    ]
    perfect = [
        {"image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"], "score": 0.9}
        for a in counted
    ]
    assert coco_map(out / "annotations.json", perfect)["map50"] == pytest.approx(1.0)
    # a detection on an ignored person is neither a hit nor a false positive
    ignored = [a for a in coco["annotations"] if a["iscrowd"]][0]
    extra = {
        "image_id": ignored["image_id"],
        "category_id": 1,
        "bbox": ignored["bbox"],
        "score": 0.95,
    }
    assert coco_map(out / "annotations.json", [*perfect, extra])["map50"] == pytest.approx(1.0)

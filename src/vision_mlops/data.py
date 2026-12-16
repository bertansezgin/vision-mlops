"""MOT16 download and conversion.

Training/validation frames become a YOLO dataset. Held-out frames become COCO-style
evaluation sets (images/ + annotations.json) so every model format is scored the same way.
"""

from __future__ import annotations

import argparse
import configparser
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from vision_mlops.config import load_config, resolve

# MOT16 ground-truth classes (MOT16 paper, Table 5)
PEDESTRIAN, PERSON_ON_VEHICLE, STATIC_PERSON, DISTRACTOR, REFLECTION = 1, 2, 7, 8, 12
AMBIGUOUS = {PERSON_ON_VEHICLE, STATIC_PERSON, DISTRACTOR, REFLECTION}


def download(url: str, raw_dir: Path) -> Path:
    """Download and extract MOT16 (train split only). Skips work already done."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_dir = raw_dir / "train"
    if train_dir.is_dir() and any(train_dir.iterdir()):
        return train_dir
    zip_path = raw_dir / Path(url).name
    if not zip_path.exists():
        print(f"downloading {url} -> {zip_path}")
        tmp = zip_path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.startswith("train/")]
        zf.extractall(raw_dir, members)
    return train_dir


def read_seqinfo(seq_dir: Path) -> dict[str, int | str]:
    cp = configparser.ConfigParser()
    cp.read(seq_dir / "seqinfo.ini")
    s = cp["Sequence"]
    return {
        "name": s["name"],
        "length": int(s["seqLength"]),
        "width": int(s["imWidth"]),
        "height": int(s["imHeight"]),
        "fps": float(s["frameRate"]),
        "img_dir": s.get("imDir", "img1"),
        "img_ext": s.get("imExt", ".jpg"),
    }


def read_gt(gt_path: Path) -> np.ndarray:
    """Rows: frame, id, x, y, w, h, flag, class, visibility."""
    gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)
    return gt[:, :9]


def training_boxes(gt: np.ndarray, frame: int, min_vis: float) -> np.ndarray:
    """Person boxes used as training targets: considered pedestrians and static persons."""
    rows = gt[gt[:, 0] == frame]
    keep = (((rows[:, 7] == PEDESTRIAN) & (rows[:, 6] == 1)) | (rows[:, 7] == STATIC_PERSON)) & (
        rows[:, 8] >= min_vis
    )
    return rows[keep, 2:6]


def eval_boxes(gt: np.ndarray, frame: int, min_vis: float) -> tuple[np.ndarray, np.ndarray]:
    """(boxes, ignore) for evaluation. Ignored boxes neither reward nor penalise a detection."""
    rows = gt[gt[:, 0] == frame]
    counted = (rows[:, 7] == PEDESTRIAN) & (rows[:, 6] == 1) & (rows[:, 8] >= min_vis)
    ignored = np.isin(rows[:, 7], list(AMBIGUOUS)) | (
        (rows[:, 7] == PEDESTRIAN) & (rows[:, 8] < min_vis)
    )
    keep = counted | ignored
    return rows[keep, 2:6], ignored[keep]


def frame_path(seq_dir: Path, info: dict, frame: int) -> Path:
    return seq_dir / str(info["img_dir"]) / f"{frame:06d}{info['img_ext']}"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def build_yolo_split(
    train_dir: Path, seqs: list[str], stride: int, out: Path, split: str, min_vis: float
) -> int:
    n = 0
    for seq in seqs:
        seq_dir = train_dir / seq
        info = read_seqinfo(seq_dir)
        gt = read_gt(seq_dir / "gt" / "gt.txt")
        w, h = info["width"], info["height"]
        for frame in range(1, int(info["length"]) + 1, stride):
            stem = f"{seq}_{frame:06d}"
            _link(frame_path(seq_dir, info, frame), out / "images" / split / f"{stem}.jpg")
            boxes = training_boxes(gt, frame, min_vis)
            lines = []
            for x, y, bw, bh in boxes:
                x0, y0 = max(x, 0.0), max(y, 0.0)
                x1, y1 = min(x + bw, w), min(y + bh, h)
                if x1 <= x0 or y1 <= y0:
                    continue
                cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
            label = out / "labels" / split / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(lines) + ("\n" if lines else ""))
            n += 1
    return n


def build_eval_set(
    train_dir: Path, seqs: list[str], stride: int, out: Path, min_vis: float, copy: bool
) -> dict:
    """COCO-style evaluation set: out/images/*.jpg + out/annotations.json."""
    images, annotations = [], []
    for seq in seqs:
        seq_dir = train_dir / seq
        info = read_seqinfo(seq_dir)
        gt = read_gt(seq_dir / "gt" / "gt.txt")
        for frame in range(1, int(info["length"]) + 1, stride):
            name = f"{seq}_{frame:06d}.jpg"
            dst = out / "images" / name
            if copy:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(frame_path(seq_dir, info, frame), dst)
            else:
                _link(frame_path(seq_dir, info, frame), dst)
            image_id = len(images) + 1
            images.append(
                {
                    "id": image_id,
                    "file_name": name,
                    "width": info["width"],
                    "height": info["height"],
                }
            )
            boxes, ignore = eval_boxes(gt, frame, min_vis)
            for (x, y, w, h), ign in zip(boxes, ignore, strict=True):
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [float(x), float(y), float(w), float(h)],
                        "area": float(w * h),
                        "iscrowd": int(ign),
                    }
                )
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person"}],
    }
    (out / "annotations.json").write_text(json.dumps(coco))
    return coco


def prepare(cfg: dict) -> None:
    d = cfg["data"]
    train_dir = download(d["url"], resolve(d["raw_dir"]))
    yolo = resolve(d["yolo_dir"])
    if yolo.exists():
        shutil.rmtree(yolo)
    n_train = build_yolo_split(
        train_dir, d["train_seqs"], d["train_stride"], yolo, "train", d["min_visibility"]
    )
    n_val = build_yolo_split(
        train_dir, d["val_seqs"], d["val_stride"], yolo, "val", d["min_visibility"]
    )
    (yolo / "data.yaml").write_text(
        f"path: {yolo}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
    )
    eval_sets = (
        ("val_eval", d["val_seqs"], d["val_stride"], False),  # model selection
        ("test", d["test_seqs"], 1, False),  # reported numbers
        ("gate", d["test_seqs"], d["gate_stride"], True),  # CI gate, shipped in a release
    )
    for name, seqs, stride, copy in eval_sets:
        out = resolve(f"data/{name}")
        if out.exists():
            shutil.rmtree(out)
        coco = build_eval_set(train_dir, seqs, stride, out, d["min_visibility"], copy)
        counted = sum(1 for a in coco["annotations"] if not a["iscrowd"])
        print(f"{name}: {len(coco['images'])} frames, {counted} person boxes")
    print(f"train: {n_train} frames, val: {n_val} frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    prepare(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()

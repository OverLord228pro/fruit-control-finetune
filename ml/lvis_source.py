"""Готовит кандидатов LVIS для ручной проверки полноты разметки.
В train переносит только просмотренные снимки, с указанием лицензии фото.
"""

import csv
import random
from collections import Counter
from pathlib import Path

from ml.data_download import fetch
from ml.data_labels import load_yolo, remap
from ml.data_records import CLASS_NAMES, Frame

REPO = "https://huggingface.co/datasets/henningheyen/LVIS_Fruits_And_Vegetables"
REVISION = "51362ad3532292d29e63f9e46c2cd33945ffe6b5"
NAMES = {1: "apple", 6: "banana", 44: "orange", 48: "pear"}
LOOKALIKES = {37: "lemon", 39: "lime", 40: "mandarin", 21: "clementine"}


def lvis_boxes(label: Path) -> tuple[list, str] | None:
    raw = load_yolo(label)
    ids = {box[0] for box in raw}
    targets = ids & NAMES.keys()
    distractors = ids & LOOKALIKES.keys()
    if targets and distractors or not (targets or distractors):
        return None
    kind = "+".join(LOOKALIKES[i] for i in sorted(distractors))
    return remap([box for box in raw if box[0] in NAMES], NAMES), kind


def make_review(raw: Path, limit: int, seed: int) -> Path:
    root = raw / "lvis"
    labels = sorted((root / "labels" / "train").glob("*.txt"))
    if not labels:
        raise FileNotFoundError(f"Нет YOLO-разметки LVIS в {root / 'labels' / 'train'}")
    random.Random(seed).shuffle(labels)
    path = root / "review_candidates.csv"
    counts = Counter()
    with path.open("w", encoding="utf-8", newline="") as file:
        fields = ["file", "classes", "origin", "approved", "photo_license"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for label in labels:
            candidate = lvis_boxes(label)
            if candidate is None:
                continue
            boxes, kind = candidate
            names = {CLASS_NAMES[box[0]] for box in boxes} or set(kind.split("+"))
            if any(counts[name] >= limit for name in names):
                continue
            image = f"{label.stem}.jpg"
            writer.writerow({"file": image, "classes": "+".join(sorted(names)),
                             "origin": f"{REPO}/resolve/{REVISION}/images/train/{image}"})
            counts.update(names)
    return path


def load_lvis(raw: Path, download: bool) -> list[Frame]:
    root = raw / "lvis"
    frames = []
    with (root / "reviewed.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["approved"].strip() != "1":
                continue
            name = row["file"]
            if Path(name).name != name or Path(name).suffix != ".jpg":
                raise ValueError(f"Некорректное имя фото LVIS: {name}")
            photo_license = row["photo_license"].strip()
            if not photo_license:
                raise ValueError(f"Для {name} нужна лицензия исходного фото")
            path = root / "images" / "train" / name
            label = root / "labels" / "train" / path.with_suffix(".txt").name
            candidate = lvis_boxes(label)
            if candidate is None:
                print(f"LVIS: пропуск {name}, смесь целевого класса и двойника или нет нужных рамок")
                continue
            boxes, kind = candidate
            url = f"{REPO}/resolve/{REVISION}/images/train/{name}"
            if download:
                fetch(url, path)
            frames.append(Frame(path, boxes, "lvis_fruits", f"{photo_license} (фото); Apache-2.0 (пакет HF)",
                                "train", row.get("origin") or url, negative_kind=kind))
    return frames

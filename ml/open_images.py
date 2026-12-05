"""Выбирает кандидатов Open Images V7 по официальным боксам.
Целиком исключает кадры с групповыми рамками и изображениями фруктов.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

from ml.data_download import fetch
from ml.data_records import CLASS_NAMES

GOOGLE = "https://storage.googleapis.com/openimages"
TARGETS = [name.title() for name in CLASS_NAMES]
NEGATIVES = {"train": ("Lemon",), "validation": ("Lemon", "Carrot", "Cucumber", "Tomato"),
             "test": ("Lemon",)}
URLS = {
    "train": ("v6/oidv6-train-annotations-bbox.csv",
              "2018_04/train/train-images-boxable-with-rotation.csv"),
    "validation": ("v5/validation-annotations-bbox.csv",
                   "2018_04/validation/validation-images-with-rotation.csv"),
    "test": ("v5/test-annotations-bbox.csv", "2018_04/test/test-images-with-rotation.csv"),
}


def read_candidates(labels: Path, classes: Path, split: str) -> dict:
    negatives = NEGATIVES[split]
    with classes.open(encoding="utf-8", newline="") as file:
        labels_by_id = dict(csv.reader(file))
    ids = {class_id: name for class_id, name in labels_by_id.items() if name in TARGETS + list(negatives)}
    if set(ids.values()) != set(TARGETS + list(negatives)):
        raise ValueError("В справочнике Open Images отсутствуют нужные классы")
    frames = defaultdict(list)
    rejected = set()
    with labels.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        expected = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax",
                    "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]
        if next(rows)[:len(expected)] != expected:
            raise ValueError(f"Изменилась схема CSV Open Images: {labels}")
        for image, _, label, _, x1, x2, y1, y2, _, _, group, depiction, *_ in rows:
            name = ids.get(label)
            if name in TARGETS and (group == "1" or depiction == "1"):
                rejected.add(image)
            elif name and depiction == "0":
                frames[image].append((name, x1, y1, x2, y2))
    clean = {}
    for image, boxes in frames.items():
        names = {box[0] for box in boxes}
        if image in rejected or (names & set(TARGETS) and "Lemon" in names):
            continue
        target_boxes = [box for box in boxes if box[0] in TARGETS]
        kind = "" if target_boxes else "+".join(sorted(names)).lower()
        clean[image] = target_boxes, kind
    return clean


def choose_candidates(candidates: dict, per_class: int, negatives: int, seed: int) -> dict:
    rng = random.Random(seed)
    ids = sorted(candidates)
    rng.shuffle(ids)
    selected = {}
    counts = dict.fromkeys(TARGETS, 0)
    for name in TARGETS:
        for image in ids:
            boxes, kind = candidates[image]
            names = {box[0] for box in boxes}
            if name in names and image not in selected and all(counts[n] < per_class for n in names):
                selected[image] = boxes, kind
                for target in names:
                    counts[target] += 1
    empty = sorted((image for image in ids if candidates[image][1]),
                   key=lambda image: ("lemon" not in candidates[image][1]))
    selected.update((image, candidates[image]) for image in empty[:negatives])
    return selected


def candidate_files(root: Path, split: str, download: bool) -> tuple[Path, Path, Path]:
    labels = root / split / "labels" / "detections.csv"
    meta = root / split / "metadata" / "image_ids.csv"
    classes = root / "classes.csv"
    paths = (labels, meta, classes)
    if download:
        for target, relative in zip(paths, (*URLS[split], "v5/class-descriptions-boxable.csv")):
            fetch(f"{GOOGLE}/{relative}", target)
    else:
        classes = root / split / "metadata" / "classes.csv" if not classes.is_file() else classes
    return labels, meta, classes

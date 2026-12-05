"""Читает официальные CSV Open Images и скачивает только выбранные кадры."""

import csv
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from requests import HTTPError

from ml.data_download import fetch
from ml.data_labels import yolo_box
from ml.data_records import CLASS_IDS, Frame
from ml.open_images import TARGETS
from ml.open_images_source import AWS

DISTRACTORS = {"Lemon", "Grapefruit", "Grape", "Cucumber", "Tomato"}


def annotations(labels: Path, classes: Path, selected: set[str] | None = None):
    relevant = set(TARGETS) | DISTRACTORS
    with classes.open(encoding="utf-8-sig", newline="") as file:
        names = {code: name for code, name in csv.reader(file) if name in relevant}
    boxes = defaultdict(list)
    excluded = set()
    with labels.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        expected = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax",
                    "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]
        if next(reader)[:len(expected)] != expected:
            raise ValueError(f"Неожиданные столбцы CSV {labels}")
        for image, _, label, _, x1, x2, y1, y2, _, _, group, depiction, *_ in reader:
            name = names.get(label)
            if not name or (selected is not None and image not in selected):
                continue
            if name in TARGETS and (group == "1" or depiction == "1"):
                excluded.add(image)
            elif depiction == "0":
                boxes[image].append((name, x1, y1, x2, y2))
    return {image: values for image, values in boxes.items() if image not in excluded}


def tagged(values: list) -> tuple[list, str]:
    targets = [yolo_box(CLASS_IDS[name.lower()], float(x1), float(y1), float(x2), float(y2))
               for name, x1, y1, x2, y2 in values if name in TARGETS]
    other = {name.lower() for name, *_ in values if name in DISTRACTORS}
    return targets, "+".join(sorted(other))


def metadata(path: Path, ids: set[str]) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["ImageID"]: row for row in csv.DictReader(file) if row["ImageID"] in ids}


def choose_images(candidates: dict, mode: str, limit: int, seed: int) -> list[str]:
    shuffled = sorted(candidates)
    random.Random(seed).shuffle(shuffled)
    groups = defaultdict(list)
    for image in shuffled:
        names = {entry[0] for entry in candidates[image]}
        targets = names & set(TARGETS)
        if not targets and names & {"Lemon", "Grapefruit"}:
            groups["negative"].append(image)
        elif len(targets) > 1 or (targets and names & DISTRACTORS):
            groups["mixed"].append(image)
        elif targets:
            groups[next(iter(targets))].append(image)
    limits = ({"negative": 32, "Apple": 34, "Orange": 16, "mixed": 55, "Pear": 16, "Banana": 16}
              if mode == "hard" else {"negative": 420, "mixed": limit // 8,
                                      **dict.fromkeys(TARGETS, limit // 4)})
    return [image for name, count in limits.items() for image in groups[name][:count]]


def images(root, split, ids, download):
    def find(image):
        target = root / split / "data" / f"{image}.jpg"
        if download:
            try:
                fetch(f"{AWS}/{split}/{image}.jpg", target)
            except HTTPError as error:
                if error.response.status_code != 404:
                    raise
        return image, target
    with ThreadPoolExecutor(max_workers=16) as workers:
        return {image: path for image, path in workers.map(find, ids) if path.is_file()}


def frames_from_images(root, split, ids, candidates, meta, download):
    paths = images(root, split, ids, download)
    frames = []
    for image in ids:
        if image not in paths or image not in meta:
            continue
        row = meta[image]
        boxes, kind = tagged(candidates[image])
        frames.append(Frame(paths[image], boxes, "open_images_v7",
                            f"{row['License']} (фото); CC BY 4.0 (рамки)",
                            "train" if split == "train" else "val_hard", row["OriginalLandingURL"],
                            row["Author"], negative_kind=kind))
    return frames

"""Читает манифесты и связывает каждый снимок с его YOLO TXT.
Проверяет допустимые имена подмножеств и классы проекта.
"""

import csv
from pathlib import Path

from ml.data_labels import load_yolo
from ml.data_records import CLASS_NAMES

VAL_SETS = ("val_oi", "val_kaggle", "val_pear", "val_own")


def read_rows(data: Path, name: str = "data_manifest.csv") -> list[dict]:
    with (data / "manifests" / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def label_for(image: Path) -> Path:
    return image.parent.parent / "labels" / image.with_suffix(".txt").name


def class_counts(data: Path, rows: list[dict]) -> list[int]:
    counts = [0] * len(CLASS_NAMES)
    for row in rows:
        for cls, *_ in load_yolo(label_for(data / row["file"])):
            if not 0 <= cls < len(counts):
                raise ValueError(f"{row['file']}: неизвестный класс {cls}")
            counts[cls] += 1
    return counts

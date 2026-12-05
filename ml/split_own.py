"""Делит собственную съёмку по сценам с общим идентификатором XXX.
Сначала защищает val, затем исключает близкие копии из train.
"""

import argparse
import csv
import random
import re
from pathlib import Path

from ml.data_dedup import deduplicate
from ml.data_labels import load_yolo
from ml.data_manifest import label_for, read_rows
from ml.data_output import DEDUP, MANIFEST, csv_write, relative
from ml.data_records import CLASS_NAMES, Frame, image_files

SCENE = re.compile(r"scene_(\d{3})_\d{2}")


def scene_id(image: Path) -> str:
    match = SCENE.fullmatch(image.stem)
    if not match:
        raise ValueError(f"{image.name}: ожидается имя scene_XXX_YY.jpg")
    return match[1]


def own_frames(data: Path, val_scenes: int, seed: int) -> list[Frame]:
    photos = image_files(data / "own" / "images")
    scenes = sorted({scene_id(path) for path in photos})
    if not scenes or not 0 <= val_scenes < len(scenes):
        raise ValueError("Нужна хотя бы одна собственная сцена в train")
    holdout = set(random.Random(seed).sample(scenes, val_scenes))
    lighting = {}
    meta = data / "own" / "lighting.csv"
    if meta.is_file():
        with meta.open(encoding="utf-8-sig", newline="") as file:
            lighting = {row["file"]: row["lighting"] for row in csv.DictReader(file)}
    return [Frame(photo, load_yolo(label_for(photo)), "own", "собственная съёмка",
                  "val_own" if scene_id(photo) in holdout else "train",
                  relative(photo, data), scene=scene_id(photo), lighting=lighting.get(photo.name, ""))
            for photo in photos]


def own_row(data: Path, item: Frame) -> dict:
    if any(not 0 <= cls < len(CLASS_NAMES) for cls in item.classes):
        raise ValueError(f"{item.image}: неверный ID класса")
    names = "+".join(CLASS_NAMES[cls] for cls in sorted(item.classes))
    file = relative(item.image, data)
    return dict(zip(MANIFEST, (file, file, "own", item.license, item.subset,
                               names, len(item.boxes), item.scene, item.lighting, item.origin, "", "")))


def split(data: Path, val_scenes: int, seed: int) -> None:
    public = read_rows(data, "public_manifest.csv")
    frames = [Frame(data / (row.get("original_file") or row["file"]), [],
                    row["source"], row["license"], row["subset"])
              for row in public]
    kept, removed = deduplicate(frames + own_frames(data, val_scenes, seed))
    keep = {relative(item.image, data) for item in kept}
    rows = [row for row in public if (row.get("original_file") or row["file"]) in keep]
    rows.extend(own_row(data, item) for item in kept if item.source == "own")
    old_log = read_rows(data, "public_dedup_log.csv")
    extra = [{key: relative(value, data) if isinstance(value, Path) else value
              for key, value in row.items()} for row in removed]
    csv_write(data / "manifests" / "split_manifest.csv", MANIFEST, rows)
    csv_write(data / "manifests" / "dedup_log.csv", DEDUP, old_log + extra)
    from ml.build_val import build
    build(data, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-scenes", type=int, default=0, help="число сцен в own-val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split(args.data_dir, args.val_scenes, args.seed)

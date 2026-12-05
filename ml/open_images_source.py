"""Загружает отобранные фото Open Images и переносит сведения об авторах.
Для validation использует публичный API FiftyOne и проверяет его поля.
"""

import csv
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from requests import HTTPError

from ml.data_download import fetch
from ml.data_labels import yolo_box
from ml.data_records import CLASS_IDS, Frame
from ml.open_images import NEGATIVES, TARGETS, candidate_files, choose_candidates, read_candidates

SOURCE = "open_images_v7"
AWS = "https://s3.amazonaws.com/open-images-dataset"


def val_files(zoo: Path, split: str, ids: list[str], download: bool) -> dict[str, Path]:
    if not download:
        cache = zoo / "open-images-v7" / split / "data"
        return {image: cache / f"{image}.jpg" for image in ids if (cache / f"{image}.jpg").is_file()}
    import fiftyone as fo
    import fiftyone.zoo as foz

    fo.config.dataset_zoo_dir = str(zoo)
    name = f"fruit-control-oi-{uuid.uuid4().hex[:8]}"
    try:
        dataset = foz.load_zoo_dataset(
            "open-images-v7", split=split, classes=TARGETS + list(NEGATIVES[split]),
            label_types=["detections"], max_samples=len(ids), image_ids=ids, only_matching=False,
            label_field="ground_truth", dataset_name=name,
            num_workers=6, load_hierarchy=False,
        )
        paths = {}
        for sample in dataset:
            if sample.ground_truth is None:
                continue
            frames = sample.ground_truth.detections
            if any(box.label in TARGETS and (box.IsGroupOf or box.IsDepiction) for box in frames):
                continue
            path = Path(sample.filepath)
            paths[path.stem] = path
        return paths
    finally:
        if fo.dataset_exists(name):
            fo.delete_dataset(name)


def train_files(root: Path, ids: list[str], download: bool) -> dict[str, Path]:
    def get_path(image: str) -> tuple[str, Path]:
        path = root / "train" / "data" / f"{image}.jpg"
        if download and not path.is_file():
            try:
                fetch(f"{AWS}/train/{image}.jpg", path)
            except HTTPError as error:
                if error.response.status_code != 404:
                    raise
                print(f"Open Images: фото {image} отсутствует в архиве CVDF")
        return image, path

    with ThreadPoolExecutor(max_workers=8) as pool:
        return {image: path for image, path in pool.map(get_path, ids) if path.is_file()}


def load_oi(raw: Path, split: str, per_class: int, negatives: int, seed: int, download: bool) -> list[Frame]:
    zoo = raw / "open-images"
    root = zoo / "open-images-v7"
    labels, meta, classes = candidate_files(root, split, download)
    candidates = read_candidates(labels, classes, split)
    if split == "test":
        candidates = {image: (boxes, kind) for image, (boxes, kind) in candidates.items()
                      if any(box[0] == "Pear" for box in boxes)}
    selected = choose_candidates(candidates, per_class, negatives, seed)
    if not selected:
        raise ValueError(f"Open Images {split}: нет подходящих рамок")
    ids = list(selected)
    paths = train_files(root, ids, download) if split == "train" else val_files(zoo, split, ids, download)
    absent = set(ids) - paths.keys()
    if absent:
        print(f"Open Images {split}: отсутствуют или отфильтрованы {len(absent)} из {len(ids)} кадров")
    subset = {"train": "train", "validation": "val_oi", "test": "val_pear"}[split]
    source = f"{SOURCE}_test_pear" if split == "test" else SOURCE
    result = []
    with meta.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            image = row["ImageID"]
            if image not in paths:
                continue
            boxes, kind = selected[image]
            converted = [yolo_box(CLASS_IDS[name.lower()], float(x1), float(y1), float(x2), float(y2))
                         for name, x1, y1, x2, y2 in boxes]
            license = f'{row["License"]} (фото); CC BY 4.0 (рамки)'
            result.append(Frame(paths[image], converted, source, license, subset,
                                row["OriginalLandingURL"], row["Author"], negative_kind=kind))
    if not result:
        raise ValueError(f"Open Images {split}: нет локальных фото, попробуйте --download")
    return result

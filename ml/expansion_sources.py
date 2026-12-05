"""Подбирает размеченные кадры из исходных тренировочных частей."""

import csv
import io
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from requests import RequestException

from ml.banana_geometry import checked_box
from ml.data_download import fetch
from ml.data_labels import load_yolo, remap, yolo_box
from ml.data_records import CLASS_IDS, Frame
from ml.dfv_extend import select as select_dfv
from ml.dfv_source import AUTHOR, NAMES, RECORD, SPLITS, TARGETS
from ml.extra_sources import PACKEAT, orchard_apples, polygon_boxes, store_member
from ml.finetune_open_images import annotations, frames_from_images, metadata, tagged
from ml.prepare_finetune import conflicting_labels


def fetch_open_images(data, cache, original, download, background=False):
    directory = cache / "open-images/open-images-v7"
    train = directory / "train"
    candidates = annotations(train / "labels/detections.csv", directory / "classes.csv")
    previous = {re.split(r"_(?:jpg|jpeg|png)\.rf\.", Path(row["original_file"]).stem, flags=re.I)[0]
                for row in original}
    ids = []
    kinds = defaultdict(list)
    for image_id, names in sorted(candidates.items()):
        if image_id in previous:
            continue
        boxes, kind = tagged(names)
        if boxes and not background:
            ids.append(image_id)
        if not boxes and background:
            kinds[kind].append(image_id)
    rng = random.Random(42)
    for kind, limit in (("lemon", 30), ("grapefruit", 15), ("grape", 120), ("tomato", 110), ("cucumber", 40)):
        rng.shuffle(kinds[kind])
        ids.extend(kinds[kind][:limit])
    meta = metadata(train / "metadata/image_ids.csv", set(ids))
    frames = frames_from_images(data / "public/raw/oi_expansion", "train", ids, candidates, meta, download)
    return [frame for frame in frames if not conflicting_labels(frame)]


def fetch_orchard(data, cache, original, download):
    seen = {row["origin"] for row in original if row["source"] == "applegrowth"}
    raw = data / "public/raw"
    catalogue = raw / "applegrowth/samples.json"
    if not catalogue.is_file():
        catalogue.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / "applegrowth/samples.json", catalogue)
    frames = [frame for frame in orchard_apples(raw, 712, 42, False) if frame.origin not in seen]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return [frame for frame in pool.map(lambda frame: existing_or_download(frame, download), frames)
                if frame is not None]


def existing_or_download(frame, download):
    for _ in range(3 if download else 0):
        try:
            fetch(frame.origin, frame.image)
            break
        except RequestException:
            continue
    return frame if frame.image.is_file() else None


def fetch_coco(data, cache, original, download, selection=None):
    archive_path = cache / "coco-annotations2017.zip"
    with ZipFile(archive_path) as archive, archive.open("annotations/instances_train2017.json") as source:
        coco = json.load(source)
    licenses = {row["id"]: row["url"] for row in coco["licenses"] if row["id"] in {4, 5}}
    categories = {row["id"]: row["name"] for row in coco["categories"] if row["name"] in CLASS_IDS}
    previous = {Path(row["original_file"]).name for row in original}
    selected = json.loads(selection.read_text(encoding="utf-8-sig")) if selection else {}
    images = {row["id"]: row for row in coco["images"] if row["license"] in licenses
              and row["file_name"] not in previous and (not selection or row["file_name"] in selected)}
    boxes = defaultdict(list)
    skipped = set()
    for row in coco["annotations"]:
        image, name = images.get(row["image_id"]), categories.get(row["category_id"])
        if image is None or name is None:
            continue
        if row.get("iscrowd"):
            skipped.add(image["id"])
            continue
        x, y, w, h = row["bbox"]
        width, height = image["width"], image["height"]
        if w > 0 and h > 0:
            boxes[image["id"]].append(yolo_box(CLASS_IDS[name], x / width, y / height,
                                              (x + w) / width, (y + h) / height))
    del coco

    def frame(image_id):
        image = images[image_id]
        name, labels = image["file_name"], boxes[image_id]
        background = selected.get(name) == "background"
        photo = data / "public/raw/coco_expansion" / name
        if download and not photo.is_file():
            try:
                fetch(f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{name}", photo)
            except RequestException as error:
                print(f"COCO {name}: {type(error).__name__}", flush=True)
                return None
        if photo.is_file():
            return Frame(photo, [] if background else labels, "coco2017",
                         f"{licenses[image['license']]} (фото); CC BY 4.0 (рамки)",
                         "train", image["flickr_url"], "COCO Consortium (рамки)",
                         negative_kind="cut_fruit" if background else "")

    ids = sorted(image_id for image_id, labels in boxes.items() if image_id not in skipped and 1 <= len(labels) <= 35)
    print(f"COCO: {len(ids)} кандидатов с подходящей лицензией", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        return [result for result in pool.map(frame, ids) if result is not None]


def fetch_packeat(data, cache, original, review):
    source = cache / "packeat/segmentation_train.zip"
    reference = json.loads(review.read_text(encoding="utf-8-sig"))
    previous = {Path(row["original_file"]).name for row in original if row["source"] == "packeat"}
    examples = defaultdict(Counter)
    with ZipFile(source) as archive:
        entries = {Path(name).stem: name for name in archive.namelist() if name.endswith(".txt")}
        for filename, fruit in reference.items():
            label = entries.get(Path(filename).stem)
            if label and fruit in CLASS_IDS:
                ids = {int(line.split()[0]) for line in archive.read(label).decode("utf-8-sig").splitlines()
                       if line.strip()}
                if len(ids) == 1:
                    examples[ids.pop()][fruit] += 1
        mapping = {key: next(iter(count)) for key, count in examples.items() if len(count) == 1 and count.total() >= 3}
        print(f"PackEat: подтверждённые соответствия {mapping}", flush=True)
        frames = []
        for stem, label in sorted(entries.items()):
            filename = stem + ".jpg"
            if filename in previous or not stem.isdecimal():
                continue
            lines = [line for line in archive.read(label).decode("utf-8-sig").splitlines() if line.strip()]
            ids = {int(line.split()[0]) for line in lines}
            if len(ids) != 1 or ids.isdisjoint(mapping) or not 1 <= len(lines) <= 25:
                continue
            try:
                boxes = polygon_boxes(lines, CLASS_IDS[mapping[ids.pop()]])
            except ValueError:
                continue
            if len(boxes) > 1 and max(box[3] * box[4] for box in boxes) > 0.65:
                continue
            path = store_member(archive, label.removesuffix(".txt") + ".jpg",
                                data / "public/raw/packeat_expansion" / filename)
            frames.append(Frame(path, boxes, "packeat_extra", "CC BY 4.0", "train", PACKEAT,
                                "S. Nesteruk, S. Illarionova и соавторы", negative_kind="retail"))
    return frames


def fetch_dfv(data, original, source):
    previous = {Path(row["original_file"]).name for row in original if row["source"].startswith("dfv16")}
    root = data / "public/raw/dfv16_full"
    docs = data / "public/raw/dfv16_extended/documentation.zip"
    selected = select_dfv(docs, previous, 6000, 0, 42)
    selected += dfv_background(docs, previous)
    frames = []
    with ZipFile(source) as archive:
        for _, name, target, classes in selected:
            prefix = "01_YOLO_Detection/train"
            txt = Path(name).with_suffix(".txt").name
            label = store_member(archive, f"{prefix}/labels/{txt}", root / "labels" / txt)
            boxes = remap([box for box in load_yolo(label) if box[0] in NAMES], NAMES)
            if bool(boxes) != bool(target) or len(boxes) > 45:
                continue
            kinds = {name.lower() for name in classes if name in {"Lemon", "Kiwi", "Mango", "Tomato", "Pomegranate"}}
            kind = "+".join(sorted(kinds)) or "retail"
            image = store_member(archive, f"{prefix}/images/{name}", root / "images" / name)
            frame = Frame(image, boxes, "dfv16_full", "CC BY 4.0", "train", RECORD, AUTHOR, negative_kind=kind)
            if not conflicting_labels(frame):
                frames.append(frame)
    return frames


def dfv_background(docs, previous):
    with ZipFile(docs) as archive, archive.open(SPLITS) as file:
        rows = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")))
    random.Random(42).shuffle(rows)
    kinds = ("Lemon", "Kiwi", "Mango", "Tomato", "Pomegranate")
    counts = Counter()
    result = []
    for row in rows:
        filename = row["filename"]
        classes = set(row["class_names_present"].split(";"))
        eligible = [name for name in kinds if name in classes and counts[name] < 60]
        if row["split"] != "train" or filename in previous or classes.intersection(TARGETS) or not eligible:
            continue
        if Path(filename).name == filename and Path(filename).suffix.lower() == ".jpg":
            result.append(("train", filename, (), classes))
            counts[min(eligible, key=counts.__getitem__)] += 1
    return result


def fetch_ripeness(data, source, check=False):
    root = data / "public/raw/banana_ripeness_extra"
    out = []
    with ZipFile(source) as archive:
        for image in sorted(archive.namelist()):
            if "/images/train/" not in image or not image.lower().endswith((".jpg", ".jpeg")):
                continue
            name = Path(image).name
            label = str(Path(image.replace("/images/", "/labels/")).with_suffix(".txt")).replace("\\", "/")
            label = store_member(archive, label, root / "labels" / Path(label).name)
            boxes = load_yolo(label)
            if not boxes or any(box[0] not in {0, 1, 2} for box in boxes):
                continue
            photo = store_member(archive, image, root / "images" / name)
            labels = [(CLASS_IDS["banana"], *box[1:]) for box in boxes]
            if check:
                box = checked_box(photo, labels)
                if box is None:
                    continue
                labels = [box]
            out.append(Frame(photo, labels, "banana_ripeness", "CC BY 4.0", "train",
                             "https://data.mendeley.com/datasets/56c75hvm7r/1"))
    return out

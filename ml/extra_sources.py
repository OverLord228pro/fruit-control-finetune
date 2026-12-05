"""Конвертирует архивы груш, фруктов LVIS и фотосъёмки Label Studio в четыре класса."""

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from zipfile import ZipFile

import requests

from ml.data_download import fetch
from ml.data_labels import load_yolo, remap, yolo_box
from ml.data_records import CLASS_IDS, Frame
from ml.lvis_source import LOOKALIKES, NAMES, REPO as LVIS
from ml.inference import from_yolo
from ml.metrics import iou
from ml.pear640_source import REPO as PEAR, REVISION

COCO = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
FRUITS = "johnatanvq/fruits-dataset"
COCO_FRUITS = {"banana", "apple", "orange"}
ORCHARD = "https://huggingface.co/datasets/Voxel51/AppleGrowthVision"
ORCHARD_REVISION = "7a37e5dcefe577762fda84c7f24363abb65daff4"
PACKEAT = "https://zenodo.org/records/16901178"


def store_member(archive, member, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.is_file():
        content = archive.read(member)
        with NamedTemporaryFile(dir=output.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(content)
        temporary.replace(output)
    return output


def pear640(raw, seed, download):
    source = raw / "pear640-github.zip"
    if download:
        fetch(f"https://codeload.github.com/ai-agriculture-circuits-and-systems/Pear640/zip/{REVISION}", source)
    folder = f"Pear640-{REVISION}"
    with ZipFile(source) as archive:
        coco = json.loads(archive.read(f"{folder}/annotations/pears_instances_train.json"))
        labels = defaultdict(list)
        for box in coco["annotations"]:
            if box["category_id"] == 1 and not box.get("iscrowd"):
                labels[box["image_id"]].append(box["bbox"])
        photos = sorted(coco["images"], key=lambda row: row["file_name"])
        random.Random(seed).shuffle(photos)
        frames, seen = [], set()
        for row in photos:
            name = Path(row["file_name"]).name
            scene = Path(name).stem.rsplit("_", 1)[0]
            if scene in seen or not labels[row["id"]]:
                continue
            boxes = [yolo_box(CLASS_IDS["pear"], x / row["width"], y / row["height"],
                              (x + w) / row["width"], (y + h) / row["height"])
                     for x, y, w, h in labels[row["id"]]]
            path = store_member(archive, f"{folder}/pears/images/{name}", raw / "pear640-github/images" / name)
            frames.append(Frame(path, boxes, "pear640", "CC BY 4.0", "train",
                                f"{PEAR}/blob/{REVISION}/pears/images/{name}", "AI in Agriculture, Circuits and Systems",
                                scene=scene))
            seen.add(scene)
    return frames


def coco_reference(raw, names, download):
    """Сверяет лицензии и рамки LVIS с исходными метаданными тех же фото COCO."""
    source = raw / "coco-annotations2017.zip"
    if download:
        fetch(COCO, source)
    photos = {}
    boxes = defaultdict(list)
    with ZipFile(source) as archive:
        for split in ("train", "val"):
            with archive.open(f"annotations/instances_{split}2017.json") as file:
                data = json.load(file)
            licenses = {row["id"]: row["url"] for row in data["licenses"] if row["id"] in {4, 5}}
            categories = {row["id"]: row["name"] for row in data["categories"] if row["name"] in COCO_FRUITS}
            images = {row["id"]: row for row in data["images"]
                      if row["license"] in licenses and row["file_name"] in names}
            for row in images.values():
                photos[row["file_name"]] = licenses[row["license"]], row["flickr_url"]
            for row in data["annotations"]:
                image = images.get(row["image_id"])
                name = categories.get(row["category_id"])
                if image is None or name is None:
                    continue
                x, y, w, h = row["bbox"]
                coords = (x / image["width"], y / image["height"],
                          (x + w) / image["width"], (y + h) / image["height"])
                boxes[image["file_name"]].append((CLASS_IDS[name], coords))
            del data
    return photos, boxes


def corroborated(boxes, official):
    pear = CLASS_IDS["pear"]
    predicted = [(cls, from_yolo(x, y, w, h)) for cls, x, y, w, h in boxes if cls != pear]
    if len(predicted) != len(official):
        return False
    remaining = list(official)
    for cls, coords in predicted:
        options = [(iou(coords, reference), i) for i, (other, reference) in enumerate(remaining) if cls == other]
        score, index = max(options, default=(0.0, -1))
        if score < 0.50:
            return False
        remaining.pop(index)
    return True


def lvis_coco(raw, archive_path, seed, download, excluded):
    limits = {"apple": 650, "banana": 850, "pear": 450, "orange": 400, "negative": 220}
    counts, frames = Counter(), []
    with ZipFile(archive_path) as archive:
        names = {name for name in archive.namelist() if "/images/train/" in name and name.endswith(".jpg")}
        photos, official = coco_reference(raw, {Path(name).name for name in names}, download)
        labels = sorted(name for name in archive.namelist() if "/labels/train/" in name and name.endswith(".txt"))
        random.Random(seed).shuffle(labels)
        for label in labels:
            image = label.replace("/labels/", "/images/").removesuffix(".txt") + ".jpg"
            name = Path(image).name
            if image not in names or name not in photos or name in excluded:
                continue
            lines = [line.split() for line in archive.read(label).decode("utf-8-sig").splitlines() if line.strip()]
            ids = {int(cls) for cls, *_ in lines}
            targets = ids & NAMES.keys()
            distractors = ids & LOOKALIKES.keys()
            if (targets and distractors) or not (targets or distractors):
                continue
            groups = {NAMES[cls] for cls in targets} or {"negative"}
            if any(counts[group] >= limits[group] for group in groups):
                continue
            boxes = []
            for cls, x, y, w, h in lines:
                if int(cls) in targets:
                    x, y, w, h = map(float, (x, y, w, h))
                    boxes.append(yolo_box(CLASS_IDS[NAMES[int(cls)]], x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            if len(boxes) > 30 or not corroborated(boxes, official[name]):
                continue
            license_url, flickr = photos[name]
            path = store_member(archive, image, raw / "lvis-coco/images" / name)
            kind = "+".join(LOOKALIKES[i] for i in sorted(distractors))
            frames.append(Frame(path, boxes, "lvis_coco", license_url + " (фото); Apache-2.0 (пакет HF)",
                                "train", flickr or LVIS, negative_kind=kind))
            counts.update(groups)
    return frames


def hf_fruits(raw, revision):
    base = f"https://huggingface.co/datasets/{FRUITS}/resolve/{revision}/fruitsData"
    response = requests.get(f"https://huggingface.co/api/datasets/{FRUITS}/tree/{revision}/fruitsData/images",
                            params={"limit": 1000}, timeout=30)
    response.raise_for_status()
    names = [Path(row["path"]).name for row in response.json() if row["type"] == "file"]
    root = raw / "fruits-label-studio"
    catalogue = fetch(f"{base}/classes.txt", root / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    mapping = dict(enumerate(name.lower().strip() for name in catalogue))

    def frame(name):
        txt = Path(name).with_suffix(".txt").name
        label = fetch(f"{base}/labels/{quote(txt)}", root / "labels" / txt)
        boxes = remap(load_yolo(label), mapping)
        if not boxes:
            return None
        url = f"{base}/images/{quote(name)}"
        path = fetch(url, root / "images" / name)
        return Frame(path, boxes, "johnatanvq", "CC BY 4.0", "train", url, "Johnatan VQ")

    images = [name for name in sorted(names) if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}]
    with ThreadPoolExecutor(max_workers=12) as pool:
        return [item for item in pool.map(frame, images) if item]


def orchard_apples(raw, limit, seed, download):
    root = raw / "applegrowth"
    url = f"{ORCHARD}/resolve/{ORCHARD_REVISION}"
    source = fetch(f"{url}/samples.json", root / "samples.json") if download else root / "samples.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["samples"]
    eligible = [row for row in rows if 1 <= len((row.get("ground_truth") or {}).get("detections", [])) <= 25]
    random.Random(seed).shuffle(eligible)
    selected, scenes = [], set()
    for row in eligible:
        scene = row["group"]["_id"]["$oid"]
        if scene not in scenes:
            selected.append(row)
            scenes.add(scene)
        if len(selected) >= limit:
            break

    def frame(row):
        path = Path(row["filepath"])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != "data":
            raise ValueError(f"Неожиданный путь в AppleGrowthVision: {path}")
        image = root / path
        image_url = f"{url}/{quote(path.as_posix())}"
        if download:
            fetch(image_url, image)
        try:
            boxes = [yolo_box(CLASS_IDS["apple"], x, y, x + w, y + h)
                     for box in row["ground_truth"]["detections"] if box["label"] == "apple"
                     for x, y, w, h in [box["bounding_box"]]]
        except ValueError:
            return None
        return Frame(image, boxes, "applegrowth", "CC BY 4.0", "train",
                     image_url, "Fraunhofer HHI / Fraunhofer IVI", negative_kind="orchard")

    with ThreadPoolExecutor(max_workers=10) as pool:
        return [row for row in pool.map(frame, selected) if row is not None and row.boxes]


def polygon_boxes(lines, class_id):
    boxes = []
    for line in lines:
        _, *coords = line.split()
        if len(coords) < 6 or len(coords) % 2:
            raise ValueError("Для каждого полигона нужны минимум три пары координат")
        xs, ys = list(map(float, coords[::2])), list(map(float, coords[1::2]))
        boxes.append(yolo_box(class_id, min(xs), min(ys), max(xs), max(ys)))
    return boxes


def packeat_reviewed(raw, review):
    kinds = json.loads(review.read_text(encoding="utf-8-sig"))
    root = raw / "packeat"
    prefix = "segmentation_train/segmentation_train/train/"
    frames = []
    with ZipFile(root / "segmentation_train.zip") as archive:
        for name, kind in sorted(kinds.items()):
            if not Path(name).stem.isdigit() or Path(name).name != name or Path(name).suffix != ".jpg":
                raise ValueError(f"Неожиданное имя кадра PackEat: {name}")
            image = store_member(archive, prefix + name, root / "reviewed" / name)
            boxes = []
            if kind in CLASS_IDS:
                label = prefix + Path(name).with_suffix(".txt").name
                lines = [line for line in archive.read(label).decode("utf-8-sig").splitlines() if line.strip()]
                boxes = polygon_boxes(lines, CLASS_IDS[kind])
            frames.append(Frame(image, boxes, "packeat", "CC BY 4.0", "train", PACKEAT,
                                "S. Nesteruk, S. Illarionova и соавторы", negative_kind="retail" if boxes else kind))
    return frames

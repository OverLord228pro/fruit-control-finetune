"""Импортирует проверенные форматы Kaggle и экспорт Pears v8.
Исходные test/valid используются только в соответствующих подмножествах val.
"""

from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

from ml.data_download import kaggle_folder, roboflow_folder
from ml.data_labels import class_names, load_yolo, remap, voc_labels
from ml.data_records import Frame, image_files

MBKINACI = "mbkinaci/fruit-images-for-object-detection"
LAKSHAY = "lakshaytyagi01/fruit-detection"
PEARS = "https://universe.roboflow.com/fit3146/pears-8p46p/dataset/8"
FRUITDET = "https://huggingface.co/datasets/sirunchained/fruit-dataset-annotation"


def load_mbkinaci(raw: Path, download: bool) -> list[Frame]:
    root = kaggle_folder(raw, "mbkinaci", MBKINACI, download)
    frames = []
    for split, subset in [("train", "train"), ("test", "val_kaggle")]:
        for image in image_files(root / f"{split}_zip" / split):
            with Image.open(image) as photo:
                try:
                    boxes = voc_labels(image.with_suffix(".xml"), photo.size)
                except (ValueError, ElementTree.ParseError, FileNotFoundError) as error:
                    print(f"mbkinaci: пропуск {image.name}: {error}")
                    continue
            if boxes:
                frames.append(Frame(image, boxes, "mbkinaci", "CC0 (карточка Kaggle)", subset,
                                    f"https://www.kaggle.com/datasets/{MBKINACI}"))
    return frames


def yolo_frames(root: Path, splits: dict[str, str], source: str, license: str, url: str) -> list[Frame]:
    names = class_names(root / "data.yaml")
    frames = []
    for split, subset in splits.items():
        for image in image_files(root / split / "images"):
            label = root / split / "labels" / image.with_suffix(".txt").name
            try:
                boxes = remap(load_yolo(label), names)
            except (ValueError, KeyError, FileNotFoundError) as error:
                print(f"{source}: пропуск {image.name}: {error}")
                continue
            if boxes:
                frames.append(Frame(image, boxes, source, license, subset, url))
    return frames


def load_lakshay(raw: Path, download: bool) -> list[Frame]:
    root = kaggle_folder(raw, "lakshay", LAKSHAY, download)
    if (root / "Fruits-detection").is_dir():
        root /= "Fruits-detection"
    return yolo_frames(root, {"train": "train"}, "lakshay", "CC0 (карточка Kaggle)",
                       f"https://www.kaggle.com/datasets/{LAKSHAY}")


def load_roboflow(raw: Path, download: bool) -> list[Frame]:
    root = roboflow_folder(raw, download)
    return yolo_frames(root, {"train": "train", "valid": "val_pear", "test": "val_pear"},
                       "roboflow_pears_v8", "CC BY 4.0", PEARS)


def load_fruitdet(raw: Path) -> list[Frame]:
    root = raw / "fruitdet" / "data" / "pear"
    frames = []
    for split, subset in [("train", "train"), ("val", "val_pear"), ("test", "val_pear")]:
        for image in image_files(root / "images" / split):
            labels = root / "labels" / split
            names = dict(enumerate((labels / "classes.txt").read_text(encoding="utf-8-sig").splitlines()))
            boxes = remap(load_yolo(labels / image.with_suffix(".txt").name), names)
            if boxes:
                frames.append(Frame(image, boxes, "fruitdet", "CC BY 4.0", subset, FRUITDET))
    return frames

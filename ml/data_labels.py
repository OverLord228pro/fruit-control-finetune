"""Переводит Pascal VOC и чужие YOLO-id в четыре класса проекта.
Проверяет размеры и обрезает рамки по границе изображения.
"""

import math
from pathlib import Path
from xml.etree import ElementTree

import yaml

from ml.data_records import CLASS_IDS, Box


def yolo_box(class_id: int, x1: float, y1: float, x2: float, y2: float) -> Box:
    if not all(math.isfinite(coord) for coord in (x1, y1, x2, y2)):
        raise ValueError("Координаты рамки должны быть конечными числами")
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(1, x2), min(1, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Пустая рамка или рамка за границей снимка")
    return class_id, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def voc_labels(path: Path, image_size: tuple[int, int]) -> list[Box]:
    root = ElementTree.parse(path).getroot()
    width, height = (int(root.findtext(f"size/{axis}", "0")) for axis in ("width", "height"))
    if (width, height) == (0, 0):
        width, height = image_size
    if (width, height) != image_size:
        raise ValueError(f"{path}: размеры XML {(width, height)} и фото {image_size} различаются")
    boxes = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip().lower()
        if name in CLASS_IDS:
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{key}", "nan"))
                              for key in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(yolo_box(CLASS_IDS[name], x1 / width, y1 / height, x2 / width, y2 / height))
    return boxes


def load_yolo(path: Path) -> list[Box]:
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            class_id, x, y, width, height = line.split()
            x, y, width, height = map(float, (x, y, width, height))
            boxes.append(yolo_box(int(class_id), x - width / 2, y - height / 2,
                                  x + width / 2, y + height / 2))
    return boxes


def class_names(path: Path) -> dict[int, str]:
    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def remap(boxes: list[Box], names: dict[int, str]) -> list[Box]:
    output = []
    for class_id, *coords in boxes:
        name = names[class_id].lower().strip()
        name = {"pears": "pear", "orange/orange fruit": "orange"}.get(name, name)
        if name in CLASS_IDS:
            output.append((CLASS_IDS[name], *coords))
    return output

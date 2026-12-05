"""Читает официальный набор с COCO JSON и нормализует рамки."""

import json
from pathlib import Path

from PIL import Image, ImageOps

from ml.data_records import CLASS_IDS
from ml.predict_folder import input_photos


def coco_truth(images, source):
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if data.get("bbox_format", "ltwh") != "ltwh":
        raise ValueError("COCO должен содержать рамки в формате x, y, ширина, высота")
    categories = {item["id"]: CLASS_IDS.get(item["name"].lower().strip()) for item in data["categories"]}
    photos = {photo.relative_to(images).as_posix(): photo for photo in input_photos(images)}
    by_id = {}
    truth = {}
    for row in data["images"]:
        name = Path(row["file_name"].replace("\\", "/")).as_posix()
        if name not in photos or name in truth or row["id"] in by_id:
            raise ValueError(f"В COCO отсутствует фото или повторяется ID/имя: {name}")
        size = row["width"], row["height"]
        with Image.open(photos[name]) as image:
            if ImageOps.exif_transpose(image).size != size:
                raise ValueError(f"Размеры фото и COCO различаются: {name}")
        by_id[row["id"]] = (name, *size)
        truth[name] = []
    if photos.keys() - truth.keys():
        names = ", ".join(sorted(photos.keys() - truth.keys())[:5])
        raise ValueError(f"Нет записи COCO для фото: {names}")
    for row in data["annotations"]:
        kind = categories.get(row["category_id"])
        if kind is None or row.get("iscrowd") or row["image_id"] not in by_id:
            raise ValueError(f"Неизвестный класс, общая рамка или неизвестное фото в COCO: {row.get('id')}")
        name, width, height = by_id[row["image_id"]]
        x, y, w, h = row["bbox"]
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError(f"Рамка COCO выходит за пределы фото: {name}")
        truth[name].append((kind, (x / width, y / height, (x + w) / width, (y + h) / height)))
    return [(photo, truth[name]) for name, photo in photos.items()]

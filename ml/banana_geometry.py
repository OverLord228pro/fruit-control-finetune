"""Проверяет исходные рамки одиночных бананов на светлом фоне."""

import numpy as np
from PIL import Image, ImageOps

from ml.inference import from_yolo, to_yolo
from ml.metrics import iou


def foreground_bounds(photo):
    photo.thumbnail((540, 540))
    red, green, blue = np.moveaxis(np.asarray(photo, dtype=np.int16), -1, 0)
    mask = (np.maximum(red, green) - blue > 24) & (red + green > blue * 2 + 60)
    y, x = np.where(mask)
    if len(x) < photo.width * photo.height * 0.015:
        return None
    bounds = []
    for level in (0.008, 0.992):
        bounds.extend(float(np.quantile(points, level)) / size
                      for points, size in ((x, photo.width), (y, photo.height)))
    return tuple(bounds)


def checked_box(path, boxes):
    if len(boxes) != 1:
        return None
    with Image.open(path) as image:
        orientation = image.getexif().get(274)
        photo = ImageOps.exif_transpose(image).convert("RGB")
    expected = foreground_bounds(photo)
    if expected is None:
        return None
    kind, *coords = boxes[0]
    original = from_yolo(*coords)
    x1, y1, x2, y2 = original
    rotated = {
        3: (1 - x2, 1 - y2, 1 - x1, 1 - y1),
        6: (1 - y2, x1, 1 - y1, x2),
        8: (y1, 1 - x2, y2, 1 - x1),
    }.get(orientation, original)
    best = max((original, rotated), key=lambda box: iou(box, expected))
    return (kind, *to_yolo(best)) if iou(best, expected) >= 0.68 else None

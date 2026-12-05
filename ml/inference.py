"""Превращает предсказания Ultralytics в нормализованные рамки.
Одинаковая геометрия используется для сравнения и YOLO TXT.
"""

from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from ml.metrics import XYXY


def predict(model, file: Path, confidence: float, size: int, device: str):
    start = perf_counter()
    with Image.open(file) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    result = model.predict(image, conf=max(0.0, confidence - 1e-6),
                           imgsz=size, device=device, verbose=False)[0]
    boxes = []
    for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
        coords = (x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height)
        if x1 < x2 and y1 < y2 and score >= confidence:
            boxes.append((int(cls), score, coords))
    return boxes, (perf_counter() - start) * 1000


def from_yolo(x: float, y: float, w: float, h: float) -> XYXY:
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def to_yolo(coords: XYXY) -> XYXY:
    x1, y1, x2, y2 = coords
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def device_name() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "0" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"

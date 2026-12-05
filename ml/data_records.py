"""Общий порядок классов и формат одного кадра.
Рамки хранятся как нормализованные координаты YOLO.
"""

from dataclasses import dataclass
from pathlib import Path

CLASS_NAMES = ("apple", "banana", "pear", "orange")
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

Box = tuple[int, float, float, float, float]


@dataclass
class Frame:
    image: Path
    boxes: list[Box]
    source: str
    license: str
    subset: str
    origin: str = ""
    author: str = ""
    scene: str = ""
    lighting: str = ""
    negative_kind: str = ""

    @property
    def classes(self) -> set[int]:
        return {box[0] for box in self.boxes}


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Нет папки с фото: {folder}")
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTS)

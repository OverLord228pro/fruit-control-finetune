"""Ищет повторные снимки по имени серии Roboflow и pHash.
Кадры val получают приоритет над train, включая перекодированные копии.
"""

import re
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from ml.data_records import Frame

DISTANCE = 6


def photo_hashes(path: Path) -> tuple[int, ...]:
    with Image.open(path) as file:
        image = ImageOps.exif_transpose(file).convert("L").resize((64, 64), Image.Resampling.LANCZOS)
    hashes = []
    for base in (image, ImageOps.mirror(image)):
        for angle in (0, 90, 180, 270):
            variant = base if angle == 0 else base.rotate(angle, expand=True)
            hashes.append(int(str(imagehash.phash(variant)), 16))
    return tuple(hashes)


def version_key(frame: Frame) -> str:
    stem = frame.image.stem
    oi_id = re.fullmatch(r"([a-f0-9]{16})(?:_(?:jpg|jpeg|png)\.rf\..+)?", stem, re.I)
    if oi_id:
        return "open-images/" + oi_id[1].lower()
    if ".rf." in stem:
        return f"{frame.source}/{stem.split('.rf.', 1)[0].lower()}"
    return ""


def duplicate_of(frame: Frame, hashes: tuple[int, ...], seen: list, distance: int = DISTANCE):
    key = version_key(frame)
    for old, old_hashes, old_key in seen:
        if key and key == old_key:
            return old, "версия одного кадра", None
        delta = min((hashes[0] ^ variant).bit_count() for variant in old_hashes)
        if delta <= distance:
            return old, "pHash", delta
    return None


def deduplicate(frames: list[Frame], distance: int = DISTANCE) -> tuple[list[Frame], list[dict]]:
    seen = []
    kept = []
    removed = []
    for frame in sorted(frames, key=lambda item: (item.subset == "train", item.source != "own")):
        hashes = photo_hashes(frame.image)
        match = duplicate_of(frame, hashes, seen, distance)
        # Даже исключённый кадр val защищает train от близких копий.
        seen.append((frame, hashes, version_key(frame)))
        if not match:
            kept.append(frame)
            continue
        old, reason, delta = match
        removed.append({"file": frame.image, "subset": frame.subset,
                        "matched_file": old.image, "matched_subset": old.subset,
                        "reason": reason, "distance": delta})
    return kept, removed

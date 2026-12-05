"""Импортирует открытые фотографии груш Pear640 из исходного train.
Из серии тайлов одного оригинального снимка берётся один кадр.
"""

import random
from pathlib import Path

from ml.data_download import fetch, kaggle_folder
from ml.data_labels import load_yolo, remap
from ml.data_records import Frame

DATASET = "projectlzp201910094/pear640"
REPO = "https://github.com/ai-agriculture-circuits-and-systems/Pear640"
REVISION = "b7a464b1df47e6afc18b617c688c3338882a57e9"


def load_pear640(raw: Path, seed: int, download: bool) -> list[Frame]:
    root = kaggle_folder(raw, "pear640", DATASET, download)
    listing = root / "train.txt"
    if download:
        url = f"https://raw.githubusercontent.com/ai-agriculture-circuits-and-systems/Pear640/{REVISION}/pears/sets/train.txt"
        fetch(url, listing)
    names = sorted(set(listing.read_text(encoding="utf-8-sig").split()))
    random.Random(seed).shuffle(names)
    seen, frames = set(), []
    for name in names:
        if Path(name).name != name or "." in name:
            raise ValueError(f"Недопустимое имя Pear640: {name}")
        scene = name.rsplit("_", 1)[0]
        if scene in seen:
            continue
        label = root / "labels" / f"{name}.txt"
        image = root / "images" / f"{name}.jpg"
        if not label.is_file() or not image.is_file():
            continue
        try:
            boxes = remap(load_yolo(label), {0: "pear"})
        except (ValueError, KeyError) as error:
            print(f"Pear640: пропуск {name}: {error}")
            continue
        if boxes:
            seen.add(scene)
            frames.append(Frame(image, boxes, "pear640", "CC BY 4.0", "train", REPO,
                                "AI in Agriculture, Circuits and Systems"))
            if len(frames) >= 250:
                break
    return frames

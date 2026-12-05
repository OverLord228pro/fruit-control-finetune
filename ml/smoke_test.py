"""Сохраняет рамки и рабочий счёт на кадрах ручной проверки."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from backend.app.detector import load_model, settings, weights_path
from ml.data_records import CLASS_NAMES
from ml.inference import device_name, predict
from ml.predict_folder import input_photos


def inspect(source, destination, model, cfg, device, threshold):
    with Image.open(source) as image:
        photo = ImageOps.exif_transpose(image).convert("RGB")
    photo.thumbnail((1440, 1440))
    draw = ImageDraw.Draw(photo)
    boxes, _ = predict(model, source, cfg.conf_low, cfg.imgsz, device)
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for kind, score, (x1, y1, x2, y2) in sorted(boxes, key=lambda row: row[1]):
        name = CLASS_NAMES[kind]
        accepted = score >= threshold
        counts[name] += int(accepted)
        color = "#62edaa" if accepted else "#ffcf3d"
        x1, y1, x2, y2 = x1 * photo.width, y1 * photo.height, x2 * photo.width, y2 * photo.height
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        title = f"{name} {score:.0%}"
        left, top = x1 + 1, max(0, y1 - 13)
        draw.rectangle((left, top, left + draw.textlength(title) + 4, top + 13), fill=color)
        draw.text((left + 2, top), title, fill="#19201c")
    destination.parent.mkdir(parents=True, exist_ok=True)
    photo.save(destination, quality=91)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--output", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.images.resolve()):
        parser.error("Храните результаты вне папки исходных фото")
    cfg = settings()
    threshold = args.confidence if args.confidence is not None else cfg.conf_work
    if not cfg.conf_low <= threshold <= 1:
        parser.error("Порог должен быть не ниже conf_low и не выше 1")
    photos = input_photos(args.images)
    model = load_model(args.weights)
    device = args.device or device_name()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "counts.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["file", *CLASS_NAMES])
        writer.writeheader()
        for photo in photos:
            relative = photo.relative_to(args.images)
            output = args.output / relative.with_suffix(".jpg")
            counts = inspect(photo, output, model, cfg, device, threshold)
            writer.writerow(dict(file=relative.as_posix(), **counts))
    print(f"Проверено {len(photos)} фото при пороге {threshold:.2f}")


if __name__ == "__main__":
    main()

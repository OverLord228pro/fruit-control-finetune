"""Прогоняет фото организаторов с готовыми весами и замороженным порогом.
Сохраняет YOLO TXT, CSV и JSON со скоростью и параметрами.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from backend.app.detector import load_model, settings, weights_path
from ml.data_records import CLASS_NAMES, IMAGE_EXTS
from ml.evaluate import hardware
from ml.inference import device_name, predict, to_yolo
from ml.metrics import mean

FIELDS = ["file", "class_id", "class_name", "confidence", "x_center", "y_center", "width", "height"]


def run(folder: Path, output: Path, weights: Path, device: str) -> None:
    cfg = settings()
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Папка результатов должна лежать отдельно от исходных кадров")
    photos = sorted(file for file in folder.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_EXTS)
    if not photos:
        raise ValueError(f"В {folder} нет JPEG/PNG")
    if len({file.with_suffix("") for file in photos}) != len(photos):
        raise ValueError("Два фото с разными расширениями имеют одинаковое имя для TXT")
    model = load_model(weights)
    predict(model, photos[0], cfg.conf_work, cfg.imgsz, device)
    output.mkdir(parents=True, exist_ok=True)
    times = []
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for image in photos:
            relative = image.relative_to(folder)
            boxes, ms = predict(model, image, cfg.conf_work, cfg.imgsz, device)
            times.append(ms)
            label = output / "labels" / relative.with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            with label.open("w", encoding="utf-8") as text:
                for cls, confidence, coords in boxes:
                    normalized = [f"{value:.8f}" for value in to_yolo(coords)]
                    writer.writerow([relative.as_posix(), cls, CLASS_NAMES[cls], f"{confidence:.8f}", *normalized])
                    text.write(" ".join([str(cls), *normalized, f"{confidence:.8f}"]) + "\n")
                if not boxes:
                    writer.writerow([relative.as_posix(), "", "", "", "", "", "", ""])
    run_data = dict(images=len(photos), conf_work=cfg.conf_work, imgsz=cfg.imgsz, weights=weights.name,
                    weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                    hardware=hardware(device), mean_ms=mean(times))
    (output / "run.json").write_text(json.dumps(run_data, indent=2) + "\n", encoding="utf-8")
    print(f"Обработано {len(photos)} кадров, в среднем {mean(times):.1f} мс на кадр")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/organizers"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--device")
    args = parser.parse_args()
    run(args.folder, args.output, args.weights, args.device or device_name())

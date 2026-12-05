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


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_freeze(freeze, weights, cfg):
    state = json.loads(freeze.read_text(encoding="utf-8"))
    if state["weights_sha256"] != file_sha256(weights):
        raise ValueError("SHA-256 весов отличается от записи в freeze.json")
    if state["config"] != cfg.model_dump():
        raise ValueError("Параметры приложения отличаются от записи в freeze.json")
    if state["classes"] != list(CLASS_NAMES):
        raise ValueError("Порядок классов отличается от записи в freeze.json")
    return state


def input_photos(folder: Path) -> list[Path]:
    photos = sorted(file for file in folder.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_EXTS)
    if not photos:
        raise ValueError(f"В {folder} нет JPEG/PNG")
    if len({file.with_suffix("").as_posix().casefold() for file in photos}) != len(photos):
        raise ValueError("Два фото с разными расширениями имеют одинаковое имя для TXT")
    return photos


def run(folder: Path, output: Path, weights: Path, device: str, freeze: Path | None = None) -> None:
    cfg = settings()
    frozen = check_freeze(freeze, weights, cfg) if freeze is not None else None
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Папка результатов должна лежать отдельно от исходных кадров")
    photos = input_photos(folder)
    model = load_model(weights)
    predict(model, photos[0], cfg.conf_low, cfg.imgsz, device)
    output.mkdir(parents=True, exist_ok=True)
    times = []
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for image in photos:
            relative = image.relative_to(folder)
            raw, ms = predict(model, image, cfg.conf_low, cfg.imgsz, device)
            boxes = [box for box in raw if box[1] >= cfg.conf_work]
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
                    weights_sha256=file_sha256(weights),
                    hardware=hardware(device), mean_ms=mean(times))
    if frozen:
        run_data["freeze"] = frozen
    (output / "run.json").write_text(json.dumps(run_data, indent=2) + "\n", encoding="utf-8")
    print(f"Обработано {len(photos)} кадров, в среднем {mean(times):.1f} мс на кадр")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/organizers"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--device")
    parser.add_argument("--freeze", type=Path, default=Path("docs/freeze.json"),
                        help="запись о зафиксированных весах и пороге")
    parser.add_argument("--organizers", action="store_true", help="требовать официальную заморозку")
    args = parser.parse_args()
    if args.organizers and check_freeze(args.freeze, args.weights, settings())["purpose"] != "organizers":
        parser.error("Для официального набора нужна запись с целью organizers")
    run(args.folder, args.output, args.weights, args.device or device_name(), args.freeze)

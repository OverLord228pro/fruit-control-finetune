"""Считает метрики на предоставленной разметке YOLO с замороженными настройками."""

import argparse
import csv
import json
import math
from pathlib import Path

from backend.app.detector import load_model, settings, weights_path
from ml.data_records import CLASS_NAMES
from ml.eval_summary import summarize
from ml.inference import device_name, from_yolo, predict
from ml.judge_coco import coco_truth
from ml.metrics import Observation, count_errors, mean
from ml.predict_folder import check_freeze, hardware, input_photos


def judge_pairs(images, labels):
    photos = input_photos(images)
    needed = {photo.relative_to(images).with_suffix(".txt"): photo for photo in photos}
    available = {file.relative_to(labels) for file in labels.rglob("*.txt") if file.is_file()}
    for difference, message in ((needed.keys() - available, "Нет TXT для фото"),
                                (available - needed.keys(), "Нет фото для TXT")):
        if difference:
            names = ", ".join(sorted(path.as_posix() for path in difference)[:5])
            raise ValueError(f"{message} ({len(difference)}): {names}")
    return [(photo, labels / label) for label, photo in needed.items()]


def judge_boxes(file, class_ids, first_id):
    boxes = []
    for line_number, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, x, y, w, h = line.split()
            label = int(label) - first_id
            x, y, w, h = map(float, (x, y, w, h))
            if label not in class_ids or not all(math.isfinite(value) for value in (x, y, w, h)):
                raise ValueError
            x1, y1, x2, y2 = from_yolo(x, y, w, h)
            tolerance = 0.00001
            if not (-tolerance <= x1 < x2 <= 1 + tolerance and -tolerance <= y1 < y2 <= 1 + tolerance):
                raise ValueError
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
            if x1 >= x2 or y1 >= y2:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{file}, строка {line_number}: неверный класс или рамка YOLO из 5 полей") from error
        boxes.append((class_ids[label], (x1, y1, x2, y2)))
    return boxes


def report_files(output, names, observations, report):
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "counts.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", *[f"absolute_error_{name}" for name in CLASS_NAMES]])
        writer.writerows([name, *errors] for name, errors in zip(names, count_errors(observations, report["conf_work"])))
    md = ["# Оценка размеченного набора", "",
          f"Фото: {report['images']}. Пустых кадров: {report['empty_images']}. Порог: {report['conf_work']:.2f}.", "",
          "| Класс | Рамки в разметке | TP | FP | FN | Precision | Recall | F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in report["by_class"].items():
        counts = " | ".join(str(row[key]) for key in ("boxes", "tp", "fp", "fn"))
        rates = " | ".join(f"{row[key]:.2%}" for key in ("precision", "recall", "f1"))
        md.append(f"| {name} | {counts} | {rates} |")
    md.extend(["", f"- Macro Precision {report['macro_precision']:.2%}",
               f"- Macro Recall {report['macro_recall']:.2%}", f"- mAP50 {report['map50']:.2%}",
               f"- mAP50:95 {report['map50_95']:.2%}", f"- Macro F1 {report['macro_f1']:.2%}",
               f"- MAE подсчёта {report['count_mae']:.3f}", ""])
    (output / "metrics.md").write_text("\n".join(md), encoding="utf-8")


def score(args):
    cfg = settings()
    frozen = check_freeze(args.freeze, args.weights, cfg)
    if frozen["purpose"] != "organizers" and not args.demo:
        raise ValueError("Официальный прогон требует freeze.json с целью organizers")
    inputs = (args.images, args.labels) if args.labels else (args.images,)
    if any(args.output.resolve().is_relative_to(root.resolve()) for root in inputs):
        raise ValueError("Папка результата должна лежать отдельно от фото и разметки")
    if args.coco:
        pairs = coco_truth(args.images, args.coco)
    else:
        class_ids = dict(enumerate(CLASS_NAMES.index(name) for name in args.class_order))
        pairs = [(photo, judge_boxes(label, class_ids, args.first_id)) for photo, label in
                 judge_pairs(args.images, args.labels)]
    if args.expected_images is not None and len(pairs) != args.expected_images:
        raise ValueError(f"Ожидалось {args.expected_images} фото, найдено {len(pairs)}")
    device = args.device or device_name()
    model = load_model(args.weights)
    predict(model, pairs[0][0], 0.001, cfg.imgsz, device)
    observations = []
    for photo, boxes in pairs:
        predicted, ms = predict(model, photo, 0.001, cfg.imgsz, device)
        observations.append(Observation("organizers", "", boxes, predicted, ms))
    report = summarize(observations, cfg.conf_work)
    del report["citrus_test"]
    report.update(conf_work=cfg.conf_work, imgsz=cfg.imgsz, iou=0.50, freeze=frozen, hardware=hardware(device),
                  demo=args.demo, label_format="COCO" if args.coco else "YOLO",
                  mean_ms=mean([item.milliseconds for item in observations]))
    if args.labels:
        report.update(first_id=args.first_id, label_order=args.class_order)
    for key in ("precision", "recall"):
        report[f"macro_{key}"] = mean([row[key] for row in report["by_class"].values()])
    report_files(args.output, [photo.relative_to(args.images).as_posix() for photo, _ in pairs], observations, report)
    print(f"Оценено {len(pairs)} фото. Отчёт: {args.output / 'metrics.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    hand_labels = parser.add_mutually_exclusive_group(required=True)
    hand_labels.add_argument("--labels", type=Path, help="папка с разметкой YOLO TXT")
    hand_labels.add_argument("--coco", type=Path, help="файл с разметкой COCO JSON")
    parser.add_argument("--output", type=Path, default=Path("runs/judges_score"))
    parser.add_argument("--freeze", type=Path, default=Path("docs/freeze.json"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--class-order", choices=CLASS_NAMES, nargs=4, default=CLASS_NAMES)
    parser.add_argument("--first-id", type=int, choices=(0, 1), default=0)
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--demo", action="store_true", help="проверить команду на демонстрационных данных")
    parser.add_argument("--device")
    args = parser.parse_args()
    if set(args.class_order) != set(CLASS_NAMES):
        parser.error("В порядке классов должны быть все четыре разных названия")
    try:
        score(args)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

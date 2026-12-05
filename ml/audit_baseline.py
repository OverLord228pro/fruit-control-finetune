"""Измеряет качество текущих весов при рабочем пороге приложения."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import torch
import ultralytics

from backend.app.detector import Settings, load_model, settings, weights_path
from ml.data_labels import class_names, load_yolo
from ml.data_manifest import VAL_SETS, label_for, read_rows
from ml.data_records import CLASS_NAMES
from ml.eval_summary import summarize
from ml.inference import device_name, from_yolo, predict
from ml.metrics import Observation, iou

IOU = 0.50
AP_CONF = 0.001
BACKGROUND = len(CLASS_NAMES)


def best_overlap(box, truth, available):
    return max(available, key=lambda index: (iou(box, truth[index][1]), index), default=None)


def classify_boxes(frame):
    """Сначала фиксирует TP, затем сопоставляет оставшиеся рамки разных классов."""
    matches = []
    available = set(range(len(frame.truth)))
    errors = []
    for cls, score, box in sorted(frame.predicted, key=lambda item: -item[1]):
        same_class = [index for index in available if frame.truth[index][0] == cls]
        best = best_overlap(box, frame.truth, same_class)
        if best is not None and iou(box, frame.truth[best][1]) >= IOU:
            matches.append((cls, cls, f"IoU {iou(box, frame.truth[best][1]):.2f}"))
            available.remove(best)
        else:
            errors.append((cls, score, box))

    for cls, score, box in errors:
        best = best_overlap(box, frame.truth, available)
        if best is not None and iou(box, frame.truth[best][1]) >= IOU:
            matches.append((frame.truth[best][0], cls, f"уверенность {score:.2f}"))
            available.remove(best)
        else:
            matches.append((BACKGROUND, cls, f"уверенность {score:.2f}"))
    matches.extend((frame.truth[index][0], BACKGROUND, "нет совпавшей рамки")
                   for index in sorted(available))
    return matches


def confusion_and_examples(files, frames):
    matrix, examples = Counter(), {}
    for file, frame in zip(files, frames):
        for actual, predicted, detail in classify_boxes(frame):
            matrix[actual, predicted] += 1
            sample = f"`{Path(file).name}` ({detail})"
            if actual == predicted:
                examples.setdefault((actual, "TP"), sample)
            else:
                examples.setdefault((actual, "FN"), sample)
                examples.setdefault((predicted, "FP"), sample)
    return matrix, examples


def observations(data, rows, model, cfg, device):
    working, ranking = [], []
    for index, row in enumerate(rows, 1):
        file = data / row["file"]
        truth = [(cls, from_yolo(x, y, w, h)) for cls, x, y, w, h in load_yolo(label_for(file))]
        raw, ms = predict(model, file, cfg.conf_low, cfg.imgsz, device)
        accepted = [item for item in raw if item[1] >= cfg.conf_work]
        candidates, _ = predict(model, file, AP_CONF, cfg.imgsz, device)
        working.append(Observation(row["subset"], row["negative_kind"], truth, accepted, ms))
        ranking.append(Observation(row["subset"], row["negative_kind"], truth, candidates))
        if index % 50 == 0:
            print(f"Проверено {index} из {len(rows)} кадров val", flush=True)
    return working, ranking


def metric_lines(working, ranking, confidence):
    groups = {"Объединённый val": (working, ranking)}
    for subset in VAL_SETS:
        selected = [frame for frame in working if frame.subset == subset]
        if selected:
            groups[subset] = selected, [frame for frame in ranking if frame.subset == subset]

    lines = ["## Метрики", "", "| Набор | Фото | mAP50 | mAP50:95 | Macro F1 | MAE подсчёта |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, (operating, all_scores) in groups.items():
        scores = summarize(operating, confidence)
        ap = summarize(all_scores, confidence)
        lines.append(f"| {name} | {scores['images']} | {ap['map50']:.3f} | {ap['map50_95']:.3f} | "
                     f"{scores['macro_f1']:.3f} | {scores['count_mae']:.3f} |")
    lines.extend(["", "| Класс на объединённом val | Рамки | TP | FP | FN | Precision | Recall | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    combined = summarize(working, confidence)
    for name, row in combined["by_class"].items():
        lines.append(f"| {name} | {row['boxes']} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    citrus = combined["citrus_test"]
    if citrus["images"]:
        lines.extend(["", f"На фоновых кадрах с цитрусами модель нашла orange в "
                      f"{citrus['false_oranges']} из {citrus['images']} кадров."])
    return lines


def matrix_lines(rows, working):
    matrix, examples = confusion_and_examples([row["file"] for row in rows], working)
    names = (*CLASS_NAMES, "фон")
    lines = ["## Матрица ошибок", "", "Строка — класс по разметке, столбец — предсказанный класс. "
             "Столбец «фон» показывает пропуски, строка «фон» — лишние детекции.", "",
             "| Разметка / предсказание | " + " | ".join(names) + " |",
             "|---|---:|---:|---:|---:|---:|"]
    for actual, name in enumerate(names):
        counts = " | ".join(str(matrix[actual, predicted]) for predicted in range(len(names)))
        lines.append(f"| {name} | {counts} |")
    lines.extend(["", "## Примеры на val", "", "| Класс | Верная рамка (TP) | Лишняя (FP) | Пропуск (FN) |",
                  "|---|---|---|---|"])
    for cls, name in enumerate(CLASS_NAMES):
        cells = " | ".join(examples.get((cls, kind), "—") for kind in ("TP", "FP", "FN"))
        lines.append(f"| {name} | {cells} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--dataset-yaml", type=Path, default=Path("docs/training_log/public_train/dataset.yaml"))
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--conf-work", type=float, help="рабочий порог для повтора исходного аудита")
    parser.add_argument("--imgsz", type=int, help="размер входа для повтора исходного аудита")
    parser.add_argument("--report", type=Path, default=Path("docs/finetune/baseline.md"))
    args = parser.parse_args()

    model = load_model(args.weights)
    if model.names != class_names(args.dataset_yaml):
        raise ValueError(f"ID классов в весах расходятся с {args.dataset_yaml}: {model.names}")
    with args.weights.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    current = settings()
    cfg = Settings(conf_low=current.conf_low,
                   conf_work=args.conf_work if args.conf_work is not None else current.conf_work,
                   imgsz=args.imgsz if args.imgsz is not None else current.imgsz)
    rows = [row for row in read_rows(args.data_dir) if row["subset"] in VAL_SETS]
    if not rows or any(not row["file"].startswith("val_sets/") for row in rows):
        raise ValueError("Для проверки нужен манифест с итоговым val из data/val_sets")
    missing = [row["file"] for row in rows if not (args.data_dir / row["file"]).is_file()
               or not label_for(args.data_dir / row["file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Отсутствуют фото или TXT для {len(missing)} кадров val, первый: {missing[0]}")

    working, ranking = observations(args.data_dir, rows, model, cfg, args.device)
    print(f"model.names = {model.names}")
    lines = ["# Базовая проверка модели", "", f"Весовой файл `{args.weights.name}` · SHA-256 `{digest}`.",
             f"Архитектура `{model.model.yaml.get('yaml_file', 'не указана')}`. Классы `{model.names}`.",
             f"Рабочий порог `{cfg.conf_work}`, нижний порог `{cfg.conf_low}`, размер входа `{cfg.imgsz}`.",
             f"Устройство `{args.device}`, PyTorch `{torch.__version__}`, Ultralytics `{ultralytics.__version__}`.", "",
             "Precision, Recall и F1 измерены при IoU ≥ 0,50 и рабочем пороге. "
             "Для mAP модель отдала рамки от 0,001, далее они отсортированы по уверенности. "
             "mAP50:95 усредняет IoU от 0,50 до 0,95 с шагом 0,05. "
             "MAE — среднее |предсказано − размечено| по всем кадрам и четырём классам.", ""]
    lines += metric_lines(working, ranking, cfg.conf_work) + [""] + matrix_lines(rows, working)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт сохранён в {args.report}")


if __name__ == "__main__":
    main()

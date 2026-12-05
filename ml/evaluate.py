"""Оценивает val и подбирает рабочий порог по Macro F1.
Сохраняет JSON, Markdown и новый conf_work в config.json.
"""

import argparse
import json
import platform
from pathlib import Path

import psutil

from backend.app.detector import CONFIG, load_model, settings, weights_path
from ml.data_labels import load_yolo
from ml.data_manifest import VAL_SETS, label_for, read_rows
from ml.eval_summary import best_threshold, summarize
from ml.inference import device_name, from_yolo, predict
from ml.metrics import Observation, mean


def hardware(device: str) -> dict:
    cpu = platform.processor()
    if platform.system() == "Darwin":
        from subprocess import check_output
        cpu = check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if device != "cpu" and device != "mps":
        import torch
        gpu = torch.cuda.get_device_name(int(device.split(":")[-1])) if torch.cuda.is_available() else device
    else:
        gpu = cpu if device == "mps" else ""
    return dict(platform=platform.platform(), device=device, cpu=cpu, gpu=gpu,
                ram_gib=round(psutil.virtual_memory().total / 1024**3, 1))


def evaluate(data: Path, weights: Path, device: str) -> dict:
    rows = [row for row in read_rows(data) if row["subset"] in VAL_SETS]
    if not rows or any(not row["file"].startswith("val_sets/") for row in rows):
        raise ValueError("Сначала соберите итоговую валидацию")
    model = load_model(weights)
    size = settings().imgsz
    predict(model, data / rows[0]["file"], 0.001, size, device)
    frames = []
    for index, row in enumerate(rows, 1):
        file = data / row["file"]
        truth = [(cls, from_yolo(x, y, w, h)) for cls, x, y, w, h in load_yolo(label_for(file))]
        found, ms = predict(model, file, 0.001, size, device)
        frames.append(Observation(row["subset"], row["negative_kind"], truth, found, ms))
        if index % 50 == 0:
            print(f"Проверено кадров: {index}/{len(rows)}", flush=True)
    threshold, sweep = best_threshold(frames)
    groups = {"combined": summarize(frames, threshold)}
    for name in VAL_SETS:
        subset = [frame for frame in frames if frame.subset == name]
        if subset:
            groups[name] = summarize(subset, threshold)
    return dict(weights=weights.name, conf_work=threshold, imgsz=size, thresholds=sweep,
                hardware=hardware(device), mean_ms=mean([frame.milliseconds for frame in frames]), sets=groups)


def markdown(result: dict) -> str:
    lines = ["# Оценка модели", "", f"Веса — `{result['weights']}`. Порог — {result['conf_work']}.",
             f"Среднее время на кадр — {result['mean_ms']:.1f} мс, устройство — {result['hardware']['device']}.",
             "", "| Набор | Фото | mAP50 | mAP50:95 | Macro F1 | MAE | Точный счёт |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, group in result["sets"].items():
        lines.append(f"| {name} | {group['images']} | {group['map50']:.3f} | {group['map50_95']:.3f} | "
                     f"{group['macro_f1']:.3f} | {group['count_mae']:.3f} | "
                     f"{group['exact_counts']}/{group['images']} |")
    for name, group in result["sets"].items():
        lines.extend(["", f"## {name}", "", "| Класс | Рамки | Precision | Recall | F1 |",
                      "|---|---:|---:|---:|---:|"])
        for cls, item in group["by_class"].items():
            lines.append(f"| {cls} | {item['boxes']} | {item['precision']:.3f} | "
                         f"{item['recall']:.3f} | {item['f1']:.3f} |")
        citrus = group["citrus_test"]
        lines.append(f"\nПроверка цитрусовых — ложный orange в {citrus['false_oranges']} из {citrus['images']} кадров."
                     if citrus["images"] else "\nОтдельных негативов с цитрусовыми в наборе нет.")
    return "\n".join(lines) + "\n"


def read_observations(data, rows, model, size, device, confidence=0.001):
    frames = []
    for row in rows:
        file = data / row["file"]
        truth = [(cls, from_yolo(x, y, w, h)) for cls, x, y, w, h in load_yolo(label_for(file))]
        boxes, ms = predict(model, file, confidence, size, device)
        frames.append(Observation(row["subset"], row["negative_kind"], truth, boxes, ms))
    return frames


def dense_diagnostics(frames, threshold):
    """Проверяет недосчёт в плотной выкладке и ошибки яблоко/груша."""
    from collections import Counter

    from ml.metrics import iou

    dense = [frame for frame in frames if len(frame.truth) >= 5]
    missing, extra = Counter(), Counter()
    confused = Counter()
    for frame in frames:
        targets = list(frame.truth)
        detections = sorted((item for item in frame.predicted if item[1] >= threshold),
                            key=lambda item: -item[1])
        for kind, _, box in detections:
            score, index = max(((iou(box, truth), i) for i, (_, truth) in enumerate(targets)),
                               default=(0.0, -1))
            if score >= 0.50:
                correct, _ = targets.pop(index)
                if {correct, kind} == {0, 2}:
                    confused[(correct, kind)] += 1
        if len(frame.truth) >= 5:
            expected = Counter(kind for kind, _ in frame.truth)
            actual = Counter(kind for kind, _, _ in detections)
            missing.update(expected - actual)
            extra.update(actual - expected)
    return dict(dense_images=len(dense), dense_undercount=sum(missing.values()),
                dense_overcount=sum(extra.values()), apple_as_pear=confused[(0, 2)],
                pear_as_apple=confused[(2, 0)])


def compare(data, models, device, destination, baseline_threshold, image_size=None, manifest="data_manifest.csv"):
    """Оценивает несколько чекпойнтов на одинаковых фото и держит hard вне подбора порога."""
    from ml.eval_summary import scores_at
    from ml.metrics import matches

    cfg = settings()
    size = image_size or cfg.imgsz
    rows = read_rows(data, manifest)
    validation = [row for row in rows if row["subset"] in VAL_SETS]
    hard = [row for row in rows if row["subset"] == "val_hard"]
    dense = [row for row in rows if row["subset"] == "val_dense"]
    if not validation or not hard:
        raise ValueError("Для сравнения нужны итоговые val и val_hard в одном манифесте")
    report = {"device": hardware(device), "imgsz": size, "models": {}}
    for name, weights in models.items():
        model = load_model(weights)
        predict(model, data / validation[0]["file"], cfg.conf_low, size, device)
        val_frames = read_observations(data, validation, model, size, device, cfg.conf_low)
        hard_frames = read_observations(data, hard, model, size, device, cfg.conf_low)
        val_ap = read_observations(data, validation, model, size, device)
        hard_ap = read_observations(data, hard, model, size, device)
        own = [frame for frame in val_frames if frame.subset == "val_own"]
        optimized, sweep = best_threshold(own or val_frames)
        threshold = baseline_threshold if name == "baseline" else optimized
        parts = {"val": (val_frames, val_ap), "val_hard": (hard_frames, hard_ap)}
        if own:
            parts["val_own"] = own, [frame for frame in val_ap if frame.subset == "val_own"]
        if dense:
            parts["val_dense"] = (read_observations(data, dense, model, size, device, cfg.conf_low),
                                  read_observations(data, dense, model, size, device))
        groups = {}
        for key, (frames, ranked) in parts.items():
            result = summarize(frames, threshold)
            ap = summarize(ranked, threshold)
            result.update(map50=ap["map50"], map50_95=ap["map50_95"])
            classes = result["by_class"].values()
            result["macro_precision"] = mean([item["precision"] for item in classes])
            result["macro_recall"] = mean([item["recall"] for item in classes])
            without_orange = [frame for frame in frames if all(cls != 3 for cls, _ in frame.truth)]
            false_orange = sum(any(cls == 3 and score >= threshold for cls, score, _ in frame.predicted)
                               for frame in without_orange)
            mixed = [frame for frame in frames if "mixed" in frame.negative_kind.split("+")
                     or len({cls for cls, _ in frame.truth}) > 1]
            orange = scores_at([matches(mixed, cls, 0.50) for cls in range(4)], threshold)["orange"]
            result.update(no_orange=len(without_orange), fp_orange_frames=false_orange,
                          mixed_orange_boxes=orange["boxes"], mixed_orange_recall=orange["recall"],
                          dense_diagnostics=dense_diagnostics(frames, threshold),
                          mean_ms=mean([frame.milliseconds for frame in frames]))
            groups[key] = result
        source = "исходный конфиг" if name == "baseline" else "val_own" if own else "val"
        report["models"][name] = dict(weights=weights.name, conf_work=threshold,
                                     threshold_source=source, sweep=sweep, groups=groups)
        print(f"Оценены {name}: val {len(val_frames)}, val_hard {len(hard_frames)}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    destination.write_text(comparison_markdown(report), encoding="utf-8")


def comparison_markdown(report):
    device = report["device"]
    hardware_name = device["gpu"] or device["cpu"] or device["device"]
    lines = ["# Сравнение моделей", "", f"Размер входа `{report['imgsz']}`, устройство `{hardware_name}`. "
             "Рабочие показатели измерены при IoU ≥ 0,50. MAE — среднее |предсказано − размечено| "
             "по кадрам и четырём классам. Macro P, Macro R и Macro F1 усредняют четыре класса. "
             "При нулевом числе эталонных рамок AP не входит в mAP, а в таблице рабочих показателей "
             "для отсутствующего класса указано 0.", "",
             "| Модель | Набор | Фото | Порог | mAP50 | mAP50:95 | Macro P | Macro R | Macro F1 | MAE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, model in report["models"].items():
        for subset, result in model["groups"].items():
            cells = " | ".join(f"{result[key]:.3f}" for key in (
                "map50", "map50_95", "macro_precision", "macro_recall", "macro_f1", "count_mae"))
            lines.append(f"| {name} | {subset} | {result['images']} | {model['conf_work']:.2f} | {cells} |")
    lines += ["", "## Перебор порогов", "", "Ячейки содержат Macro F1. Для исходной модели в основной таблице "
              "используется порог из исходного конфига.", "",
              "| Модель | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, model in report["models"].items():
        metrics = " | ".join(f"{score:.3f}" for score in model["sweep"].values())
        lines.append(f"| {name} | {metrics} |")
    for name, model in report["models"].items():
        for subset, result in model["groups"].items():
            lines += ["", f"## {name} · {subset}", "", "| Класс | Рамки | Precision | Recall | F1 |",
                      "|---|---:|---:|---:|---:|"]
            for kind, score in result["by_class"].items():
                lines.append(f"| {kind} | {score['boxes']} | {score['precision']:.3f} | "
                             f"{score['recall']:.3f} | {score['f1']:.3f} |")
            mixed = result["mixed_orange_boxes"]
            recall = f"{result['mixed_orange_recall']:.1%}" if mixed else "—"
            citrus = result["citrus_test"]
            lines += ["", f"Предсказан orange на {result['fp_orange_frames']} из {result['no_orange']} "
                      f"кадров без апельсинов. На кадрах с лимоном, лаймом или мандарином это "
                      f"{citrus['false_oranges']} из {citrus['images']}. Recall orange на смешанных кадрах "
                      f"{recall} ({mixed} эталонных рамок)."]
            detail = result.get("dense_diagnostics")
            if detail:
                lines += ["", f"Кадров с 5+ плодами: {detail['dense_images']}. Суммарный недосчёт по классам "
                          f"{detail['dense_undercount']}, пересчёт {detail['dense_overcount']}. "
                          f"При IoU ≥ 0,50 яблоко распознано как груша {detail['apple_as_pear']} раз, "
                          f"груша как яблоко {detail['pear_as_apple']} раз."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--device", default=None)
    parser.add_argument("--report", type=Path, default=Path("docs/metrics.md"))
    parser.add_argument("--keep-config", action="store_true")
    parser.add_argument("--compare", nargs=2, action="append", metavar=("ИМЯ", "ВЕСА"))
    parser.add_argument("--baseline-threshold", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, help="общий размер входа при сравнении моделей")
    parser.add_argument("--manifest", default="data_manifest.csv", help="манифест для --compare")
    args = parser.parse_args()
    if args.compare:
        models = {name: Path(file) for name, file in args.compare}
        if len(models) != len(args.compare) or "baseline" not in models:
            parser.error("Для сравнения укажите baseline и уникальные имена чекпойнтов")
        if not 0 <= args.baseline_threshold <= 1:
            parser.error("Порог baseline должен быть от 0 до 1")
        if args.imgsz is not None and (args.imgsz < 32 or args.imgsz % 32):
            parser.error("Размер входа должен быть положительным и кратным 32")
        compare(args.data_dir, models, args.device or device_name(), args.report, args.baseline_threshold,
                args.imgsz, args.manifest)
        return
    if args.imgsz is not None:
        parser.error("Для --imgsz укажите сравнение через --compare")
    result = evaluate(args.data_dir, args.weights, args.device or device_name())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(markdown(result), encoding="utf-8")
    args.report.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    if not args.keep_config:
        config = settings().model_dump()
        config["conf_work"] = result["conf_work"]
        config["conf_low"] = min(config["conf_low"], config["conf_work"] / 2)
        temporary = CONFIG.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        temporary.replace(CONFIG)
    print(markdown(result))


if __name__ == "__main__":
    main()

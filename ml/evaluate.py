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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=weights_path())
    parser.add_argument("--device", default=None)
    parser.add_argument("--report", type=Path, default=Path("docs/metrics.md"))
    parser.add_argument("--keep-config", action="store_true")
    args = parser.parse_args()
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

"""Дообучает текущие веса на RTX с независимой внутренней проверкой и лимитом времени."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
import yaml

from backend.app.detector import load_model
from ml.data_manifest import label_for, read_rows
from ml.data_records import CLASS_NAMES
from ml.train_data import balanced_sample, pack_lists, partitions


def training_lists(data, folder, split_file, seed, manifest, replay_limit=0):
    train = [row for row in read_rows(data, manifest) if row["subset"] == "train"]
    if split_file and split_file.is_file():
        control_files = {line.strip().removeprefix("$REPO/data/")
                         for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        control = [row for row in train if row["file"] in control_files]
        train = [row for row in train if row["file"] not in control_files]
    else:
        train, control = partitions(train, seed)
    if replay_limit:
        additions = {"commons_pear", "dfv16_extended", "fresno_orange"}
        replay = [row for row in train if row["source"] not in additions]
        train = balanced_sample(replay, replay_limit, seed) + [row for row in train if row["source"] in additions]
    if not train or not control:
        raise ValueError("Внутренний контроль должен быть непустой частью тренировочного пула")
    if any(not label_for(data / row["file"]).is_file() for row in train + control):
        raise FileNotFoundError("В train или внутреннем контроле нет соответствующего TXT")
    config = dict(path=str(data), train=str(pack_lists(data, train, folder, "train")),
                  val=str(pack_lists(data, control, folder, "control")), names=list(CLASS_NAMES))
    output = folder / "data.yaml"
    output.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return output, len(train), len(control)


def limit_callback(start, minutes):
    """Останавливает оптимизацию и даёт тренеру сохранить текущий чекпойнт."""
    def limit(trainer):
        if perf_counter() - start >= minutes * 60:
            trainer.stop = True
    return limit


def run(args):
    work = (args.output / args.name).resolve()
    if work.exists():
        raise FileExistsError(f"Выберите новое имя запуска: {work}")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch не видит CUDA. Проверьте драйвер NVIDIA и окружение Python")
    work.mkdir(parents=True)
    start = perf_counter()
    data, train, control = training_lists(args.data_dir.resolve(), work, args.control, args.seed,
                                          args.manifest, args.replay_limit)
    if train < args.min_train:
        raise ValueError(f"В train {train} фото, нужно минимум {args.min_train}")
    model = load_model(args.weights)
    model.add_callback("on_train_batch_end", limit_callback(start, args.minutes))
    model.add_callback("on_fit_epoch_end", limit_callback(start, args.minutes))
    options = dict(data=str(data), project=str(work), name="yolo", epochs=args.epochs, patience=args.patience,
                   imgsz=args.imgsz, batch=args.batch, amp=True, cache=False if args.cache == "off" else args.cache,
                   cos_lr=True, warmup_epochs=args.warmup_epochs, warmup_bias_lr=args.warmup_bias_lr,
                   hsv_h=0.015, optimizer="AdamW", lr0=args.lr0, device=0, seed=args.seed,
                   workers=args.workers, plots=False, freeze=args.freeze, exist_ok=False)
    details = dict(name=args.name, command=["python", "-m", "ml.finetune", *sys.argv[1:]],
                   starting_weights=args.weights.name, hypothesis=args.hypothesis, setup=options,
                   train=train, control=control, manifest=args.manifest, budget_minutes=args.minutes)
    summary = work / "run.json"
    try:
        model.train(**options)
    finally:
        details["elapsed_seconds"] = round(perf_counter() - start, 1)
        summary.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Лучший чекпойнт: {work / 'yolo/weights/best.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/stage1.pt"))
    parser.add_argument("--control", type=Path, default=Path("docs/training_log/public_train/control.txt"))
    parser.add_argument("--manifest", default="data_manifest.csv")
    parser.add_argument("--name", required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache", choices=("ram", "disk", "off"), default="ram")
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--warmup-bias-lr", type=float, default=0.1)
    parser.add_argument("--replay-limit", type=int, default=0, help="число прежних кадров вместе со всеми новыми")
    parser.add_argument("--min-train", type=int, default=1, help="минимум фактических кадров после выделения контроля")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.minutes <= 180 or args.epochs < 1 or args.batch < 1 or args.patience < 1:
        parser.error("Проверьте эпохи, patience, batch и бюджет от 0 до 180 минут")
    if not math.isfinite(args.lr0) or args.lr0 <= 0 or args.workers < 0 or args.replay_limit < 0 or args.min_train < 1:
        parser.error("Укажите положительный lr0, workers и replay-limit от 0")
    if not all(math.isfinite(value) and value >= 0 for value in (args.warmup_epochs, args.warmup_bias_lr)):
        parser.error("Параметры разогрева должны быть конечными числами от 0")
    if Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("Имя запуска должно быть простым именем папки")
    run(args)


if __name__ == "__main__":
    main()

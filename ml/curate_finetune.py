"""Сохраняет отдельный манифест без кадров с проверенными ошибками разметки."""

import argparse
import csv
from pathlib import Path

from ml.data_manifest import read_rows
from ml.data_output import csv_write
from ml.prepare_finetune import citrus_negative


def curated_rows(rows, excluded, control):
    eligible = {row["file"] for row in rows if row["subset"] == "train"} - control
    if not excluded <= eligible:
        raise ValueError("В исключениях обнаружен чужой кадр или кадр проверочной части")
    curated = [row for row in rows if row["file"] not in excluded]
    train = [row for row in curated if row["subset"] == "train"]
    negatives = sum(citrus_negative(row) for row in train)
    oranges = sum("orange" in row["classes"].split("+") for row in train)
    if negatives > oranges:
        raise ValueError("В train кадров с фоновыми цитрусами стало больше, чем кадров с апельсинами")
    return curated, negatives, oranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-manifest", default="retail_manifest.csv")
    parser.add_argument("--exclude", type=Path, default=Path("data/manifests/citrus_excluded.csv"))
    parser.add_argument("--control", type=Path, default=Path("docs/training_log/public_train/control.txt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.data_dir, args.base_manifest)
    control = {line.strip().removeprefix("$REPO/data/") for line in args.control.read_text(encoding="utf-8").splitlines()}
    with args.exclude.open(encoding="utf-8-sig", newline="") as file:
        excluded = {row["file"] for row in csv.DictReader(file)}
    curated, negatives, oranges = curated_rows(rows, excluded, control)
    csv_write(args.output, tuple(rows[0]), curated)
    print(f"Исключено из train: {len(excluded)}. Фоновые цитрусы / фото с апельсинами: {negatives}/{oranges}")


if __name__ == "__main__":
    main()

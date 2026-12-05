"""Выбирает обучающие кадры для распознавания фруктов на приёмке."""

import argparse
import random
from collections import Counter
from pathlib import Path

from ml.data_manifest import read_rows
from ml.data_output import csv_write
from ml.prepare_finetune import FIELDS, citrus_negative


def target_rows(rows, old_files, control, seed):
    pool = sorted(rows, key=lambda row: row["file"])
    random.Random(seed).shuffle(pool)
    kept = []
    counts = Counter()
    for row in pool:
        source = row["source"]
        if row["subset"] != "train" or row["file"] in control:
            kept.append(row)
            continue
        is_new = row["file"] not in old_files
        if source == "applegrowth" and is_new:
            continue
        if source == "banana_ripeness":
            group, limit = "бананы по одному", 65
        elif citrus_negative(row):
            group, limit = "фоновый цитрус", 530
        elif not row["classes"] and is_new and source != "coco2017":
            group, limit = "дополнительный фон", 150
        elif row["classes"] == "apple" and int(row["boxes"]) < 5 and source == "packeat_extra":
            group, limit = "редкая выкладка яблок", 100
        else:
            group, limit = "", len(rows)
        if counts[group] < limit:
            kept.append(row)
            counts[group] += 1
    return sorted(kept, key=lambda row: (row["subset"], row["file"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = args.data_dir
    control_file = Path("docs/training_log/public_train/control.txt")
    control = {line.removeprefix("$REPO/data/") for line in control_file.read_text(encoding="utf-8").splitlines()}
    old_files = {row["file"] for row in read_rows(data, "dense_clean_manifest.csv")}
    rows = target_rows(read_rows(data, "release_manifest.csv"), old_files, control, args.seed)
    csv_write(data / "manifests/targeted_manifest.csv", FIELDS, rows)
    train = [row for row in rows if row["subset"] == "train" and row["file"] not in control]
    distinct_control = sum(row["file"] in control for row in rows)
    print(f"Train: {len(train)}, внутренний контроль: {distinct_control}, 5+ плодов: "
          f"{sum(int(row['boxes']) >= 5 for row in train)}", flush=True)


if __name__ == "__main__":
    main()

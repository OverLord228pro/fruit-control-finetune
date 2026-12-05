"""Собирает итоговый val из готовых кандидатов и проверяет утечки.
Публичные источники с неполной разметкой остаются только в train.
"""

import argparse
import random
import shutil
from pathlib import Path

from ml.data_dedup import DISTANCE, photo_hashes, version_key
from ml.data_manifest import VAL_SETS, class_counts, label_for, read_rows
from ml.data_output import MANIFEST, csv_write
from ml.data_records import Frame

VAL_SOURCES = {
    "val_oi": {"open_images_v7"},
    "val_kaggle": {"mbkinaci"},
    "val_pear": {"fruitdet", "roboflow_pears_v8", "open_images_v7_test_pear"},
    "val_own": {"own"},
}


def overlaps(data: Path, train: list[dict], val: list[dict]) -> list[tuple[str, str]]:
    def key(row: dict) -> str:
        return version_key(Frame(Path(row.get("original_file") or row["file"]), [],
                                 row.get("source", ""), "", row.get("subset", "")))

    result = []
    val_hash = [(row["file"], (data / row["file"]).resolve(), photo_hashes(data / row["file"]), key(row))
                for row in val]
    for row in train:
        image = data / row["file"]
        signature = photo_hashes(image)[0]
        path = image.resolve()
        source_id = key(row)
        for other, other_path, hashes, other_id in val_hash:
            if (path == other_path or (source_id and source_id == other_id)
                    or any((signature ^ value).bit_count() <= DISTANCE for value in hashes)):
                result.append((row["file"], other))
                break
    return result


def choose_val(rows: list[dict], seed: int) -> list[dict]:
    val = [row for row in rows if row["subset"] in VAL_SETS]
    for row in val:
        if row["source"] not in VAL_SOURCES[row["subset"]]:
            raise ValueError(f"{row['source']} нельзя использовать в {row['subset']}")
    positives = [row for row in val if int(row["boxes"]) > 0]
    other_empty = [row for row in val if not int(row["boxes"]) and row["subset"] != "val_oi"]
    negatives = [row for row in val if not int(row["boxes"]) and row["subset"] == "val_oi"]
    random.Random(seed).shuffle(negatives)
    lemon = [row for row in negatives if "lemon" in row["negative_kind"]]
    others = [row for row in negatives if "lemon" not in row["negative_kind"]]
    need = max(0, round(len(positives) / 4) - len(other_empty))
    first = lemon[: (need + 1) // 2] + others[: need // 2]
    selected = first + [row for row in lemon + others if row not in first][: need - len(first)]
    return positives + other_empty + selected


def materialize(data: Path, rows: list[dict]) -> list[dict]:
    output = []
    for row in rows:
        source = data / row["file"]
        dest = data / "val_sets" / row["subset"] / "images" / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        label_for(dest).parent.mkdir(parents=True, exist_ok=True)
        if source != dest:
            shutil.copyfile(source, dest)
            shutil.copyfile(label_for(source), label_for(dest))
        output.append(dict(row, file=dest.relative_to(data).as_posix()))
    return output


def build(data: Path, seed: int) -> list[dict]:
    split = data / "manifests" / "split_manifest.csv"
    rows = read_rows(data, split.name if split.is_file() else "public_manifest.csv")
    train = [row for row in rows if row["subset"] == "train"]
    val = choose_val(rows, seed)
    if not val:
        raise ValueError("Нет кандидатов val")
    leaks = overlaps(data, train, val)
    if leaks:
        raise ValueError(f"Пересечения train/val: {len(leaks)}. Пересоберите train с приоритетом val. {leaks[:3]}")
    result = materialize(data, val)
    csv_write(data / "manifests" / "data_manifest.csv", MANIFEST, train + result)
    print(f"Val: {len(result)} фото, рамки apple/banana/pear/orange: {class_counts(data, result)}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.data_dir, args.seed)

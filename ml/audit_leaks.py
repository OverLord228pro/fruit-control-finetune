"""Проверяет пересечения train и итогового val по путям, ID и pHash."""

import argparse
from pathlib import Path

from ml.data_dedup import DISTANCE, photo_hashes, version_key
from ml.data_manifest import VAL_SETS, read_rows
from ml.data_output import MANIFEST, csv_write
from ml.data_records import Frame

FIELDS = ("train_file", "val_file", "val_subset", "reason", "distance")


def signature(data, row):
    path = (data / row["file"]).resolve(strict=True)
    frame = Frame(Path(row["original_file"] or row["file"]), [], row["source"], "", row["subset"])
    return path, version_key(frame), photo_hashes(path)


def reason_for(train, val):
    train_path, train_id, hashes = train
    val_path, val_id, variants = val
    if train_path == val_path:
        return "один путь", 0
    if train_id and train_id == val_id:
        return "один ID оригинала", None
    distance = min((hashes[0] ^ variant).bit_count() for variant in variants)
    if distance <= DISTANCE:
        return "pHash", distance
    return None


def find_leaks(data, train, val):
    matches = []
    val_signatures = [(row, signature(data, row)) for row in val]
    for row in train:
        current = signature(data, row)
        for other, previous in val_signatures:
            match = reason_for(current, previous)
            if match:
                reason, distance = match
                matches.append(dict(train_file=row["file"], val_file=other["file"], val_subset=other["subset"],
                                    reason=reason, distance=distance))
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", default="data_manifest.csv")
    parser.add_argument("--report", type=Path, default=Path("docs/finetune/leak_check.csv"))
    parser.add_argument("--include-extra", action="store_true", help="проверить также val_hard и val_dense")
    parser.add_argument("--filtered-manifest", type=Path, help="Копия манифеста без найденных совпадений в train")
    args = parser.parse_args()
    rows = read_rows(args.data_dir, args.manifest)
    train = [row for row in rows if row["subset"] == "train"]
    val_sets = VAL_SETS + ("val_hard", "val_dense") if args.include_extra else VAL_SETS
    val = [row for row in rows if row["subset"] in val_sets]
    if not train or not val or any(not row["file"].startswith("val_sets/") for row in val):
        raise ValueError("Нужен манифест с непустыми train и итоговым val из data/val_sets")
    if args.filtered_manifest and args.filtered_manifest.resolve() == (
            args.data_dir / "manifests" / args.manifest).resolve():
        raise ValueError("Укажите отдельный выходной манифест")

    matches = find_leaks(args.data_dir, train, val)
    csv_write(args.report, FIELDS, matches)
    excluded = {item["train_file"] for item in matches}
    if args.filtered_manifest:
        clean = [row for row in rows if row["subset"] != "train" or row["file"] not in excluded]
        fields = tuple(rows[0]) if rows else MANIFEST
        csv_write(args.filtered_manifest, fields, clean)
    print(f"Train: {len(train)}, val: {len(val)}, пар: {len(matches)}, кадров train в парах: {len(excluded)}")


if __name__ == "__main__":
    main()

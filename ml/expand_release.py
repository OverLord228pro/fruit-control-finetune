"""Готовит кандидатов, принимает список отбракованных кадров и расширяет train."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from ml.data_dedup import duplicate_of, version_key
from ml.data_manifest import read_rows
from ml.data_output import DEDUP, add_frame, csv_write, relative
from ml.data_records import Frame
from ml.expansion_sources import fetch_coco, fetch_dfv, fetch_open_images, fetch_orchard, fetch_packeat, fetch_ripeness
from ml.prepare_dense import signature
from ml.prepare_finetune import FIELDS, citrus_negative, row_kind


def original_rows(data):
    rows = read_rows(data, "dense_manifest.csv") + read_rows(data, "retail_manifest.csv")
    return list({row["file"]: row for row in rows}.values())


def candidates(args, old):
    if args.source in ("oi", "oi_background"):
        return fetch_open_images(args.data_dir, args.cache, old, args.download, args.source == "oi_background")
    if args.source in ("coco", "coco_checked"):
        selection = args.coco_selection if args.source == "coco_checked" else None
        return fetch_coco(args.data_dir, args.cache, old, args.download, selection)
    if args.source == "packeat":
        return fetch_packeat(args.data_dir, args.cache, old, args.review)
    if args.source == "orchard":
        return fetch_orchard(args.data_dir, args.cache, old, args.download)
    if args.source in ("banana", "banana_checked"):
        return fetch_ripeness(args.data_dir, args.zip, args.source == "banana_checked")
    return fetch_dfv(args.data_dir, old, args.zip)


def save_candidates(data, frames, path):
    rows = [dict(asdict(frame), image=relative(frame.image, data)) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"Получено {len(frames)} кандидатов: {path}", flush=True)


def hash_old(data, rows, pool):
    frames = [Frame(data / row["file"], [], row["source"], row["license"], row["subset"]) for row in rows]
    for row, (frame, hashes, _) in zip(rows, pool.map(signature, frames)):
        source = Frame(Path(row["original_file"]), [], row["source"], row["license"], row["subset"])
        yield frame, hashes, version_key(source)


def combine(data, old, staged, rejected, smoke=()):
    base = read_rows(data, "dense_clean_manifest.csv")
    excluded = json.loads(rejected.read_text(encoding="utf-8-sig"))
    frames = []
    for path in staged:
        rows = json.loads(path.read_text(encoding="utf-8"))
        frames.extend(Frame(**dict(row, image=data / row["image"])) for row in rows)
    log = []
    added = Counter()
    oranges = sum("orange" in row["classes"].split("+") for row in base if row["subset"] == "train")
    citrus = sum(citrus_negative(row) for row in base if row["subset"] == "train")
    with ThreadPoolExecutor(max_workers=5) as pool:
        seen = list(hash_old(data, sorted(old, key=lambda row: row["subset"] == "train"), pool))
        manual = [Frame(path, [], "smoke", "", "smoke") for path in smoke]
        seen.extend(pool.map(signature, manual))
        print(f"Проверяю {len(frames)} фото относительно {len(seen)} исходных кадров", flush=True)
        frames.sort(key=lambda frame: not frame.boxes)
        for frame, hashes, key in pool.map(signature, frames):
            file = relative(frame.image, data)
            match = duplicate_of(frame, hashes, seen)
            is_citrus = citrus_negative(dict(classes=frame.classes, negative_kind=frame.negative_kind))
            if is_citrus and citrus >= oranges:
                excluded[file] = "Достигнут лимит фоновых цитрусов"
            if file in excluded or match:
                previous, reason, distance = match or (None, excluded[file], None)
                log.append(dict(file=file, subset=frame.subset,
                                matched_file=(previous.image.name if previous.subset == "smoke"
                                              else relative(previous.image, data)) if previous else "",
                                matched_subset=previous.subset if previous else "", reason=reason, distance=distance))
                continue
            seen.append((frame, hashes, key))
            entry = add_frame(data, data / "merged" / frame.source, frame)
            entry["kind"] = row_kind(entry)
            base.append(entry)
            added[frame.source] += 1
            oranges += "orange" in entry["classes"].split("+")
            citrus += is_citrus
    csv_write(data / "manifests/release_manifest.csv", FIELDS, base)
    csv_write(data / "manifests/release_dedup.csv", DEDUP, log)
    print(f"Train до внутреннего контроля: {sum(row['subset'] == 'train' for row in base)}", flush=True)
    print(f"Добавлено: {dict(added)}", flush=True)
    print(f"Исключено: {dict(Counter(row['reason'] for row in log))}", flush=True)
    print(f"Кадры с фоновыми цитрусами / апельсинами в train: {citrus}/{oranges}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--source", choices=("oi", "oi_background", "coco", "coco_checked", "packeat",
                                            "dfv", "orchard", "banana", "banana_checked"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--review", type=Path, default=Path("data/manifests/packeat_review.json"))
    parser.add_argument("--coco-selection", type=Path, default=Path("data/manifests/release_coco_selection.json"))
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--staged", type=Path, nargs="+")
    parser.add_argument("--reject", type=Path)
    parser.add_argument("--smoke", type=Path, nargs="*", default=())
    args = parser.parse_args()
    old = original_rows(args.data_dir)
    if args.source:
        frames = candidates(args, old)
        save_candidates(args.data_dir, frames, args.data_dir / "public/raw" / f"release_{args.source}.json")
    elif args.staged and args.reject:
        combine(args.data_dir, old, args.staged, args.reject, args.smoke)
    else:
        parser.error("Укажите источник для подготовки или готовые --staged и --reject")


if __name__ == "__main__":
    main()

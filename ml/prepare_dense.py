"""Собирает широкую выборку фруктов и отдельную проверку плотных сцен."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from ml.data_dedup import duplicate_of, photo_hashes, version_key
from ml.data_labels import yolo_box
from ml.data_manifest import read_rows
from ml.data_output import DEDUP, add_frame, csv_write, relative
from ml.data_records import CLASS_IDS, Frame
from ml.dfv_source import AUTHOR, RECORD
from ml.prepare_finetune import FIELDS, row_kind

COMMONS = "https://commons.wikimedia.org/wiki/File:"


def input_frames(data, pear_review):
    raw = data / "public/raw"
    candidates = json.loads((raw / "dfv16_extended/candidates.json").read_text(encoding="utf-8"))
    frames = [Frame(data / row["file"], row["boxes"], "dfv16_extended", "CC BY 4.0", row["subset"],
                    RECORD, AUTHOR, negative_kind=row["kind"]) for row in candidates]
    for row in json.loads(pear_review.read_text(encoding="utf-8")):
        boxes = [yolo_box(CLASS_IDS["pear"], *points) for points in row["boxes"]]
        origin = COMMONS + quote(row["title"].replace(" ", "_"))
        frames.append(Frame(raw / "commons_pear" / row["file"], boxes, "commons_pear", row["license"],
                            "train", origin, row["author"]))
    return frames


def signature(frame):
    return frame, photo_hashes(frame.image), version_key(frame)


def select(data, base, compare, candidates, excluded):
    old = [Frame(data / row["file"], [], row["source"], row["license"], row["subset"]) for row in compare]
    with ThreadPoolExecutor(max_workers=6) as pool:
        seen = list(pool.map(signature, old))
    rows = list(base)
    log = []
    for frame in sorted(candidates, key=lambda item: (item.subset == "train", str(item.image))):
        hashes = photo_hashes(frame.image)
        match = duplicate_of(frame, hashes, seen)
        if match or frame.image.name in excluded:
            previous, reason, distance = match or (None, excluded[frame.image.name], None)
            log.append(dict(file=relative(frame.image, data), subset=frame.subset,
                            matched_file=relative(previous.image, data) if previous else "",
                            matched_subset=previous.subset if previous else "", reason=reason, distance=distance))
            continue
        seen.append((frame, hashes, version_key(frame)))
        dest = data / (f"merged/{frame.source}" if frame.subset == "train" else "val_sets/val_dense")
        row = add_frame(data, dest, frame)
        row["kind"] = row_kind(row)
        rows.append(row)
    return rows, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pears", type=Path, default=Path("data/manifests/commons_pears.json"))
    parser.add_argument("--reject", type=Path, required=True)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    base = read_rows(data, "fresno_phone_manifest.csv")
    all_old = read_rows(data, "retail_manifest.csv")
    compare = all_old + [row for row in base if row["source"] == "fresno_orange"]
    candidates = input_frames(data, args.pears)
    rejected = json.loads(args.reject.read_text(encoding="utf-8"))
    print(f"Сверяю {len(candidates)} кандидатов с {len(compare)} старыми фото", flush=True)
    rows, log = select(data, base, compare, candidates, rejected)
    manifests = data / "manifests"
    csv_write(manifests / "dense_manifest.csv", FIELDS, rows)
    csv_write(manifests / "dense_excluded.csv", DEDUP, log)
    print(f"Добавлено: {dict(Counter((row['subset'], row['source']) for row in rows[len(base):]))}", flush=True)
    print(f"Исключено: {dict(Counter(row['reason'] for row in log))}", flush=True)


if __name__ == "__main__":
    main()

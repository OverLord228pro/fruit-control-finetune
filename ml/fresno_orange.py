"""Добавляет проверенные смартфонные фото Fresno к публичному train."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from ml.data_dedup import duplicate_of, photo_hashes, version_key
from ml.data_download import fetch
from ml.data_labels import yolo_box
from ml.data_manifest import read_rows
from ml.data_output import DEDUP, add_frame, csv_write, relative
from ml.data_records import CLASS_IDS, Frame
from ml.extra_sources import polygon_boxes, store_member
from ml.prepare_finetune import FIELDS, manifest_stats, row_kind

SOURCE = "fresno_orange"
ORIGIN = "https://zenodo.org/records/23199294"
AUTHOR = "A. Bani Milhim, D. M. Freire Bastidas, A. Catalan; разметка K. Pasha"
ARCHIVES = {
    "annotated_images.zip": "5abba2168e6c95edbac620e80e465b7f",
    "citrus_images_numeric_stems.zip": "93cab7138c3ed1e4836c2e6251ff543a",
    "citrus_images_on_trees.zip": "dd10bec7a4868db5e8f0cc7c8bad4906",
    "checksums.csv": "308aaae97d7f9f78ea1d371b3b37e9b1",
}
PHOTO_ARCHIVES = ("citrus_images_numeric_stems.zip", "citrus_images_on_trees.zip")
REVIEW = Path("data/manifests/fresno_manual_excluded.csv")


def digest(path, algorithm):
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def members_by_name(archive, suffix):
    files = [member for member in archive.namelist() if Path(member).suffix.lower() == suffix
             and "__MACOSX" not in Path(member).parts and not Path(member).name.startswith("._")]
    indexed = {Path(member).name: member for member in files}
    if len(indexed) != len(files):
        raise ValueError(f"Повторяющиеся имена {suffix} в архиве {archive.filename}")
    return indexed


def fruit_boxes(text):
    orange = CLASS_IDS["orange"]
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        kind, *coords = line.split()
        if kind == "1":
            continue
        if kind != "0":
            raise ValueError(f"Неизвестный класс Fresno: {kind}")
        if len(coords) == 4:
            x, y, w, h = map(float, coords)
            boxes.append(yolo_box(orange, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        else:
            boxes.extend(polygon_boxes([line], orange))
    return boxes


def sample_id(name):
    match = re.fullmatch(r"(\d+)(?:_?[a-zA-Z])?_jpg\.rf\.[a-f0-9]+\.jpg", name)
    return match[1] if match else ""


def source_frames(raw, download):
    for name, expected in ARCHIVES.items():
        path = raw / name
        if download:
            fetch(f"{ORIGIN}/files/{name}?download=1", path)
        if digest(path, "md5") != expected:
            raise ValueError(f"Контрольная сумма {path.name} расходится с Zenodo")
    with (raw / "checksums.csv").open(encoding="utf-8-sig", newline="") as file:
        hashes = {Path(row["Shortened Path"]).name: row["Hash"].lower() for row in csv.DictReader(file)}
    frames = []
    with ZipFile(raw / "annotated_images.zip") as annotations:
        labels = members_by_name(annotations, ".txt")
        for name in PHOTO_ARCHIVES:
            with ZipFile(raw / name) as photos:
                for image, member in sorted(members_by_name(photos, ".jpg").items()):
                    label = labels[Path(image).with_suffix(".txt").name]
                    boxes = fruit_boxes(annotations.read(label).decode("utf-8-sig"))
                    path = store_member(photos, member, raw / "phone" / image)
                    if digest(path, "sha256") != hashes[image]:
                        raise ValueError(f"SHA-256 фото {image} расходится с Zenodo")
                    frames.append(Frame(path, boxes, SOURCE, "CC BY-SA 4.0", "train",
                                        ORIGIN, AUTHOR, scene=sample_id(image), negative_kind="orchard"))
    if len({frame.image for frame in frames}) != 576:
        raise ValueError("В двух смартфонных архивах ожидается 576 разных имён фотографий")
    return frames


def filter_repeats(data, frames, comparison_rows):
    seen = []
    for row in sorted(comparison_rows, key=lambda row: row["subset"] == "train"):
        image = data / row["file"]
        old = Frame(image, [], row["source"], row["license"], row["subset"])
        key = version_key(Frame(Path(row["original_file"]), [], old.source, old.license, old.subset))
        seen.append((old, photo_hashes(image), key))
    unique, excluded, samples = [], [], {}
    for frame in sorted(frames, key=lambda item: (-len(item.boxes), item.image.name)):
        if not frame.boxes:
            match, reason, distance = None, "нет рамки orange", None
        elif frame.scene in samples:
            match, reason, distance = samples[frame.scene], "другой ракурс того же образца", None
        else:
            hashes = photo_hashes(frame.image)
            repeat = duplicate_of(frame, hashes, seen)
            if repeat is None:
                seen.append((frame, hashes, version_key(frame)))
                if frame.scene:
                    samples[frame.scene] = frame
                unique.append(frame)
                continue
            match, reason, distance = repeat
        excluded.append(dict(file=relative(frame.image, data), subset=frame.subset,
                             matched_file=relative(match.image, data) if match else "",
                             matched_subset=match.subset if match else "", reason=reason, distance=distance))
    return unique, excluded


def publish(data, base, unique, excluded, rejected):
    added = []
    for frame in unique:
        reason = rejected.get(frame.image.name)
        if frame.image.name.startswith("IMG_"):
            reason = "смещённые рамки серии IMG"
        if reason:
            excluded.append(dict(file=relative(frame.image, data), subset="train", matched_file="",
                                 matched_subset="", reason=reason, distance=None))
            continue
        row = add_frame(data, data / "merged/fresno_phone_verified", frame)
        row["kind"] = row_kind(row)
        added.append(row)
    manifests = data / "manifests"
    csv_write(manifests / "fresno_phone_manifest.csv", FIELDS, base + added)
    csv_write(manifests / "fresno_phone_excluded.csv", DEDUP, excluded)
    stats = dict(candidates=len(added) + len(excluded), added=len(added), new_orange_boxes=sum(row["boxes"] for row in added),
                 excluded=dict(Counter(row["reason"] for row in excluded)), sets=manifest_stats(data, base + added))
    (manifests / "fresno_phone_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="скачать исходные архивы в локальный кэш")
    parser.add_argument("--review", type=Path, default=REVIEW, help="список ошибок ручной проверки")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    base = read_rows(data, "curated_manifest.csv")
    comparison = read_rows(data, "retail_manifest.csv")
    frames = source_frames(data / "public/raw" / SOURCE, args.download)
    with args.review.open(encoding="utf-8-sig", newline="") as file:
        rejected = {row["image"]: row["reason"] for row in csv.DictReader(file)}
    print(f"Смартфонных фото: {len(frames)}. Проверяю повторы по {len(comparison)} прежним фото.", flush=True)
    unique, excluded = filter_repeats(data, frames, comparison)
    stats = publish(data, base, unique, excluded, rejected)
    print(json.dumps({key: value for key, value in stats.items() if key != "sets"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Восстанавливает пары фото и TXT исходной сборки по неизменному манифесту."""

import argparse
import csv
import shutil
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

from ml.data_download import KAGGLE, fetch
from ml.data_labels import load_yolo, remap, voc_labels
from ml.data_manifest import label_for
from ml.data_records import CLASS_NAMES
from ml.extra_sources import store_member
from ml.finetune_open_images import annotations, images, tagged
from ml.open_images import candidate_files
from ml.prepare_finetune import write_labels
from ml.public_sources import LAKSHAY, MBKINACI


def store_pair(data, row, image, boxes):
    classes = "+".join(CLASS_NAMES[i] for i in sorted({box[0] for box in boxes}))
    if classes != row["classes"] or len(boxes) != int(row["boxes"]):
        raise ValueError(f"Оригинальные рамки не совпадают с манифестом для {row['file']}")
    target = data / row["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image, target)
    write_labels(label_for(target), boxes)


def restore_kaggle(data, rows, archive_path, source, handle, download):
    if download and not archive_path.is_file():
        fetch(f"{KAGGLE}/{handle}?datasetVersionNumber=1", archive_path)
    with ZipFile(archive_path) as archive:
        names = {}
        if source == "lakshay":
            vocabulary = yaml.safe_load(archive.read("Fruits-detection/data.yaml"))["names"]
            names = dict(enumerate(vocabulary)) if isinstance(vocabulary, list) else vocabulary
        for row in rows:
            prefix = f"public/raw/{source}/"
            member = row["original_file"].removeprefix(prefix)
            image = store_member(archive, member, data / row["original_file"])
            if source == "mbkinaci":
                xml = store_member(archive, Path(member).with_suffix(".xml").as_posix(), image.with_suffix(".xml"))
                with Image.open(image) as photo:
                    boxes = voc_labels(xml, photo.size)
            else:
                txt = store_member(archive, label_for(Path(member)).as_posix(), label_for(image))
                boxes = remap(load_yolo(txt), names)
            store_pair(data, row, image, boxes)


def restore_open_images(data, rows, split, download):
    if not rows:
        return
    root = data / "public/raw/open-images/open-images-v7"
    ids = {Path(row["original_file"]).stem for row in rows}
    labels, _, classes = candidate_files(root, split, download)
    candidates = annotations(labels, classes, ids)
    sources = images(root, split, sorted(ids), download)
    for row in rows:
        photo = Path(row["original_file"]).stem
        boxes, _ = tagged(candidates.get(photo, []))
        store_pair(data, row, sources[photo], boxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/baseline_manifest.csv"))
    parser.add_argument("--archives", type=Path, help="Кэш с ZIP kaggle-fruit.zip и kaggle-lakshay.zip")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    source = args.archives or data / "public/raw"
    with args.manifest.open(encoding="utf-8-sig", newline="") as manifest:
        rows = list(csv.DictReader(manifest))
    missing = [row for row in rows if not (data / row["file"]).is_file()
               or not label_for(data / row["file"]).is_file()]
    for key, archive, handle in (("mbkinaci", "kaggle-fruit.zip", MBKINACI), ("lakshay", "kaggle-lakshay.zip", LAKSHAY)):
        group = [row for row in missing if row["source"] == key]
        if group:
            restore_kaggle(data, group, source / archive, key, handle, args.download)
    for split in ("train", "validation", "test"):
        group = [row for row in missing if row["source"].startswith("open_images_v7")
                 and Path(row["original_file"]).parent.parent.name == split]
        restore_open_images(data, group, split, args.download)
    local = data / "manifests/data_manifest.csv"
    local.parent.mkdir(exist_ok=True, parents=True)
    if not local.exists():
        shutil.copyfile(args.manifest, local)
    remaining = [row["file"] for row in rows if not (data / row["file"]).is_file()
                 or not label_for(data / row["file"]).is_file()]
    if remaining:
        raise FileNotFoundError(f"Пропущенные пары {len(remaining)}, первая: {remaining[0]}")
    print(f"Проверено {len(rows)} пар базовых фото и разметки")


if __name__ == "__main__":
    main()

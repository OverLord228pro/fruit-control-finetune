"""Собирает расширенный train и отдельный val_hard по открытому набору Open Images."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from ml.data_dedup import deduplicate
from ml.data_labels import load_yolo
from ml.data_manifest import VAL_SETS, label_for
from ml.data_output import DEDUP, MANIFEST, add_frame, csv_write, relative
from ml.data_records import CLASS_IDS, CLASS_NAMES, Frame
from ml.finetune_open_images import annotations, choose_images, frames_from_images, metadata, tagged
from ml.open_images import candidate_files

FIELDS = MANIFEST + ("kind",)
CITRUS = {"lemon", "mandarin", "clementine", "lime", "grapefruit"}


def citrus_negative(row):
    return not row["classes"] and bool(set(row["negative_kind"].split("+")) & CITRUS)


def row_kind(row):
    if not int(row["boxes"]):
        return "own_negative" if row["source"] == "own" else "public_negative"
    background = set(row["negative_kind"].split("+"))
    if "+" in row["classes"] or background & (CITRUS | {"mixed", "grape", "kiwi", "cucumber", "tomato"}):
        return "mixed"
    return "positive"


def conflicting_labels(frame):
    # В разметке источника orange иногда охватывает тот же плод, что lemon или grapefruit.
    return CLASS_IDS["orange"] in frame.classes and bool(CITRUS & set(frame.negative_kind.split("+")))


def write_labels(label, boxes):
    label.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=label.parent, delete=False) as file:
        temporary = Path(file.name)
        for cls, x, y, w, h in boxes:
            file.write(f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
    temporary.replace(label)


def restore_train_labels(data, base, candidates):
    for row in base:
        image = data / row["file"]
        label = label_for(image)
        if label.is_file():
            continue
        if row["source"] != "open_images_v7" or row["subset"] != "train":
            raise FileNotFoundError(label)
        boxes, _ = tagged(candidates[Path(row["original_file"]).stem])
        names = "+".join(CLASS_NAMES[i] for i in sorted({box[0] for box in boxes}))
        if len(boxes) != int(row["boxes"]) or names != row["classes"]:
            raise ValueError(f"Состав рамок в исходнике {image.name} расходится с манифестом")
        write_labels(label, boxes)


def collect_open_images(root, split, excluded, limit, seed, download):
    paths = candidate_files(root, split, download)
    candidates = annotations(paths[0], paths[2])
    pool = {image: boxes for image, boxes in candidates.items() if image not in excluded}
    ids = choose_images(pool, "train" if split == "train" else "hard", limit, seed)
    info = metadata(paths[1], set(ids))
    print(f"Open Images {split}: {len(ids)} кандидатов из {len(pool)} фото", flush=True)
    frames = frames_from_images(root, split, ids, pool, info, download)
    print(f"Open Images {split}: доступны {len(frames)} кадров", flush=True)
    return frames, candidates


def choose_hard(candidates, selection):
    if selection is None:
        return []
    selected = json.loads(selection.read_text(encoding="utf-8"))
    known = {frame.image.stem: frame for frame in candidates}
    if not 40 <= len(selected) <= 60 or not selected.keys() <= known.keys():
        raise ValueError("Отбор val_hard должен содержать 40–60 доступных фото")
    frames = []
    for image, review in selected.items():
        frame = known[image]
        if review.get("background"):
            frame.boxes = []
        tags = review.get("tags", [])
        if tags:
            frame.negative_kind = "+".join(sorted(set(frame.negative_kind.split("+")) - {""} | set(tags)))
        frames.append(frame)
    return frames


def manifest_stats(data, rows):
    summary = {}
    for subset in ("train", *VAL_SETS, "val_hard"):
        group = [row for row in rows if row["subset"] == subset]
        if not group:
            continue
        kinds = Counter(row_kind(row) for row in group)
        classes = Counter(CLASS_NAMES[cls] for row in group
                          for cls, *_ in load_yolo(label_for(data / row["file"])))
        summary[subset] = dict(images=len(group), kinds=dict(kinds), boxes=dict(classes),
                               sources=dict(Counter(row["source"] for row in group)))
    return summary


def assemble(data, base, extra, hard):
    protected = [row for row in base if row["subset"] in (*VAL_SETS, "val_hard")]
    train = [row for row in base if row["subset"] == "train"]
    old_frames = [Frame((data / row["file"]).resolve(), [], row["source"], row["license"], row["subset"])
                  for row in protected + train]
    kept, log = deduplicate(old_frames + hard + extra)
    paths = {frame.image.resolve() for frame in kept}
    rows = protected + [row for row in train if (data / row["file"]).resolve() in paths]
    negatives = sum(citrus_negative(row) for row in rows if row["subset"] == "train")
    orange_images = sum("orange" in row["classes"].split("+") for row in rows if row["subset"] == "train")
    for frame in sorted(hard + extra, key=lambda item: (item.subset == "train", not item.boxes)):
        if frame.image.resolve() not in paths:
            continue
        train_frame = frame.subset == "train"
        if train_frame and conflicting_labels(frame):
            continue
        negative = not frame.boxes and bool(CITRUS & set(frame.negative_kind.split("+")))
        if train_frame and negative and negatives >= orange_images:
            continue
        destination = ("merged/finetune_oi" if frame.source == "open_images_v7" else f"merged/{frame.source}")
        if not train_frame:
            destination = "val_sets/val_hard"
        rows.append(add_frame(data, data / destination, frame))
        if train_frame:
            orange_images += CLASS_IDS["orange"] in frame.classes
            negatives += negative
    for row in rows:
        row["kind"] = row_kind(row)
    print(f"Публичные негативы с цитрусами / кадры с orange в train: {negatives}/{orange_images}")
    return rows, [{key: relative(value, data) if isinstance(value, Path) else value
                   for key, value in row.items()} for row in log]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=7000, help="исходный ориентир позитивных кандидатов OI")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--hard-selection", type=Path)
    parser.add_argument("--preview-hard", type=Path, help="записать CSV с кандидатами val_hard и завершить")
    args = parser.parse_args()
    with args.base_manifest.open(encoding="utf-8-sig", newline="") as file:
        base = list(csv.DictReader(file))
    data = args.data_dir.resolve()
    root = data / "public/raw/open-images/open-images-v7"
    old_ids = {Path(row["original_file"]).stem for row in base if row["source"].startswith("open_images_v7")}
    hard, _ = collect_open_images(root, "validation", old_ids, args.limit, args.seed, args.download)
    if len(hard) < 70:
        backup, _ = collect_open_images(root, "test", old_ids, args.limit, args.seed, args.download)
        hard += backup
    if args.preview_hard:
        fields = ("id", "file", "classes", "kind", "split")
        preview = [dict(id=frame.image.stem, file=str(frame.image), kind=frame.negative_kind,
                        classes="+".join(CLASS_NAMES[i] for i in sorted(frame.classes)),
                        split=frame.image.parent.parent.name) for frame in hard]
        csv_write(args.preview_hard, fields, preview)
        return
    hard = choose_hard(hard, args.hard_selection)
    extra, candidates = collect_open_images(root, "train", old_ids, args.limit, args.seed, args.download)
    restore_train_labels(data, base, candidates)
    rows, log = assemble(data, base, extra, hard)
    csv_write(data / "manifests/data_manifest.csv", FIELDS, rows)
    csv_write(data / "manifests/finetune_dedup.csv", DEDUP, log)
    stats = manifest_stats(data, rows)
    (data / "manifests/finetune_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

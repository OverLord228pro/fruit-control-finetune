"""Сохраняет пары фото/TXT и CSV с происхождением каждого кадра.
Отдельный путь val-кандидатов позволяет собрать итоговую валидацию на этапе 3.
"""

import csv
import hashlib
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import NamedTemporaryFile

from ml.data_records import CLASS_NAMES, Frame

MANIFEST = ("file", "original_file", "source", "license", "subset", "classes", "boxes", "scene", "lighting",
            "origin", "author", "negative_kind")
DEDUP = ("file", "subset", "matched_file", "matched_subset", "reason", "distance")


def relative(path: Path, root: Path) -> str:
    path, root = path.absolute(), root.absolute()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def csv_write(path: Path, fields: tuple, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def limited(frames: list[Frame], per_class: int, maximum: int) -> list[Frame]:
    """Чередует источники и классы, пока остаются места в train."""
    groups = defaultdict(deque)
    result = []
    counts = Counter()
    for frame in frames:
        if frame.subset != "train":
            result.append(frame)
        else:
            groups[frame.source, tuple(sorted(frame.classes))].append(frame)
    total = 0
    while groups and total < maximum:
        for key in list(groups):
            group = groups[key]
            frame = group.popleft()
            labels = frame.classes or {-1}
            if all(counts[frame.source, label] < per_class for label in labels):
                result.append(frame)
                counts.update((frame.source, label) for label in labels)
                total += 1
            if not group:
                del groups[key]
            if total == maximum:
                break
    return result


def add_frame(data: Path, destination: Path, frame: Frame) -> dict:
    key = hashlib.sha256(relative(frame.image, data).encode()).hexdigest()[:14]
    file = destination / "images" / f"{frame.source}_{key}{frame.image.suffix.lower()}"
    label = destination / "labels" / file.with_suffix(".txt").name
    file.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(frame.image, file)
    text = "".join(f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                   for cls, x, y, w, h in frame.boxes)
    label.write_text(text, encoding="utf-8")
    return {"file": relative(file, data), "original_file": relative(frame.image, data),
            "source": frame.source, "license": frame.license,
            "subset": frame.subset, "classes": "+".join(CLASS_NAMES[i] for i in sorted(frame.classes)),
            "boxes": len(frame.boxes), "scene": frame.scene, "lighting": frame.lighting,
            "origin": frame.origin, "author": frame.author, "negative_kind": frame.negative_kind}


def save_prepared(data: Path, frames: list[Frame], removed: list[dict]) -> list[dict]:
    rows = []
    for frame in frames:
        dest = data / ("merged/public" if frame.subset == "train" else f"public/candidates/{frame.subset}")
        rows.append(add_frame(data, dest, frame))
    keep = {data / row["file"] for row in rows}
    managed = list((data / "public" / "candidates").glob("*/images/*"))
    managed += list((data / "merged" / "public" / "images").glob("*"))
    for stale in set(managed) - keep:
        stale.unlink()
        (stale.parent.parent / "labels" / stale.with_suffix(".txt").name).unlink(missing_ok=True)
    log = [{key: relative(value, data) if isinstance(value, Path) else value
            for key, value in row.items()} for row in removed]
    csv_write(data / "manifests" / "dedup_log.csv", DEDUP, log)
    csv_write(data / "manifests" / "public_dedup_log.csv", DEDUP, log)
    csv_write(data / "manifests" / "public_manifest.csv", MANIFEST, rows)
    csv_write(data / "manifests" / "data_manifest.csv", MANIFEST, rows)
    (data / "manifests" / "split_manifest.csv").unlink(missing_ok=True)
    return rows

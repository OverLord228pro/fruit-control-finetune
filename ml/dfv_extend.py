"""Берёт новые смешанные сцены DFV16 и отдельные кадры для проверки подсчёта."""

import argparse
import csv
import io
import json
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

from remotezip import RemoteIOError, RemoteZip
from requests import Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ml.data_download import fetch
from ml.data_labels import load_yolo, remap
from ml.data_manifest import read_rows
from ml.data_records import CLASS_NAMES, Frame
from ml.dfv_source import AUTHOR, DOC_ZIP, NAMES, RECORD, SPLITS, TARGETS, YOLO_ZIP
from ml.extra_sources import store_member


def select(docs, previous, count, holdout, seed):
    with ZipFile(docs) as archive, archive.open(SPLITS) as file:
        rows = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")))
    groups = {split: defaultdict(list) for split in ("train", "test")}
    for row in rows:
        filename = row["filename"]
        if row["split"] not in groups or filename in previous:
            continue
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpg":
            raise ValueError(f"Неожиданное имя в архиве DFV16: {filename}")
        classes = set(row["class_names_present"].split(";"))
        target = tuple(sorted({TARGETS[name] for name in classes if name in TARGETS}))
        if not target:
            continue
        groups[row["split"]][target].append((filename, target, classes, int(row["n_objects"])))
    rng = random.Random(seed)
    result = []
    for split, limit in (("train", count), ("test", holdout)):
        queues = []
        for key in sorted(groups[split], key=lambda labels: (-len(labels), labels)):
            candidates = groups[split][key]
            rng.shuffle(candidates)
            candidates.sort(key=lambda row: -row[3])
            queues.append(deque(candidates))
        selected = []
        while queues and len(selected) < limit:
            for queue in queues:
                selected.append((split, *queue.popleft()[:3]))
                if len(selected) >= limit:
                    break
            queues = [queue for queue in queues if queue]
        result.extend(selected)
    return result


def download_frames(root, selected, workers, cached_only=False):
    def batch(items):
        frames = []
        with Session() as session:
            retry = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
            session.mount("https://", HTTPAdapter(max_retries=retry))
            source = (nullcontext() if cached_only else
                      RemoteZip(YOLO_ZIP, session=session, timeout=30, initial_buffer_size=2 * 1024**2))
            with source as archive:
                for split, name, target, classes in items:
                    base = f"01_YOLO_Detection/{split}"
                    txt = Path(name).with_suffix(".txt").name
                    label = root / split / "labels" / txt
                    image = root / split / "images" / name
                    if archive is None and not (label.is_file() and image.is_file()):
                        continue
                    if archive is not None:
                        try:
                            store_member(archive, f"{base}/labels/{txt}", label)
                            store_member(archive, f"{base}/images/{name}", image)
                        except (OSError, RemoteIOError) as error:
                            print(f"Загрузка группы прервана: {type(error).__name__}", flush=True)
                            break
                    boxes = remap([box for box in load_yolo(label) if box[0] in NAMES], NAMES)
                    if {CLASS_NAMES[box[0]] for box in boxes} != set(target):
                        raise ValueError(f"Рамки и манифест расходятся: {name}")
                    kind = "lemon" if "Lemon" in classes else "retail"
                    subset = "train" if split == "train" else "val_dense"
                    frames.append(Frame(image, boxes, "dfv16_extended", "CC BY 4.0", subset,
                                        RECORD, AUTHOR, negative_kind=kind))
                    if not cached_only and len(frames) % 20 == 0:
                        print(f"В группе получено {len(frames)}/{len(items)}", flush=True)
        return frames

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [frame for result in pool.map(batch, [selected[i::workers] for i in range(workers)]) for frame in result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--holdout", type=int, default=60)
    parser.add_argument("--cached-only", action="store_true", help="брать только уже скачанные пары")
    args = parser.parse_args()
    root = args.data_dir / "public/raw/dfv16_extended"
    docs = root / "documentation.zip"
    if not args.cached_only:
        fetch(DOC_ZIP, docs)
    previous = {Path(row["original_file"]).name for row in read_rows(args.data_dir, "retail_manifest.csv")
                if row["source"] == "dfv16"}
    selected = select(docs, previous, args.count, args.holdout, 42)
    frames = download_frames(root, selected, 1 if args.cached_only else 4, args.cached_only)
    rows = [dict(file=frame.image.relative_to(args.data_dir).as_posix(), subset=frame.subset,
                 kind=frame.negative_kind, boxes=frame.boxes) for frame in frames]
    (root / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Получено фото с разметкой: {len(frames)} из {len(selected)}", flush=True)


if __name__ == "__main__":
    main()

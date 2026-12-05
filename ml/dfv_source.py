"""Импортирует подходящие кадры DFV16 из исходного train.
Скачивает по частям только выбранные JPEG и TXT из ZIP.
"""

import csv
import io
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from remotezip import RemoteZip
from requests import Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ml.data_download import fetch
from ml.data_labels import load_yolo, remap
from ml.data_records import CLASS_NAMES, Frame

RECORD = "https://zenodo.org/records/22783222"
FILES = "https://zenodo.org/api/records/22783222/files"
YOLO_ZIP = FILES + "/DFV16_v1.0_YOLO_Detection.zip/content"
DOC_ZIP = FILES + "/DFV16_v1.0_Documentation.zip/content"
SPLITS = "04_Documentation/Detection_Statistics/split_assignments.csv"
NAMES = {0: "apple", 1: "apple", 3: "banana", 10: "orange", 11: "pear"}
TARGETS = {"Apple Red": "apple", "Apple Yellow": "apple", "Banana": "banana",
           "Orange": "orange", "Pear": "pear"}
AUTHOR = "Batool Abdulsatar Abdulghani"


def select(raw: Path, limit: int, per_class: int, seed: int) -> list:
    with ZipFile(raw) as source, source.open(SPLITS) as members:
        rows = list(csv.DictReader(io.TextIOWrapper(members, encoding="utf-8-sig")))
    rows = [row for row in rows if row["split"] == "train"]
    random.Random(seed).shuffle(rows)
    counts, candidates = Counter(), []
    for row in rows:
        names = set(row["class_names_present"].split(";"))
        targets = {TARGETS[name] for name in names if name in TARGETS}
        lemon = "Lemon" in names
        if targets and lemon or not (targets or lemon):
            continue
        kinds = targets or {"lemon"}
        if any(counts[name] >= per_class for name in kinds):
            continue
        filename = row["filename"]
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpg":
            raise ValueError(f"Недопустимое имя файла DFV16: {filename}")
        candidates.append((filename, targets, lemon))
        counts.update(kinds)
        if len(candidates) >= limit:
            break
    return candidates


def cache_member(archive: RemoteZip, root: Path, name: str, folder: str) -> Path:
    target = root / folder / name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        buffer = archive.read(f"01_YOLO_Detection/train/{folder}/{name}")
        with NamedTemporaryFile(dir=target.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(buffer)
        temporary.replace(target)
    return target


def convert(root: Path, selected: list, download: bool) -> list[Frame]:
    def batch(items: list) -> list[Frame]:
        output = []
        with Session() as session:
            retry = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
            session.mount("https://", HTTPAdapter(max_retries=retry))
            archive = RemoteZip(YOLO_ZIP, initial_buffer_size=1024**2, session=session, timeout=60
                                ) if download else nullcontext()
            with archive as remote:
                for filename, names, lemon in items:
                    label = Path(filename).with_suffix(".txt").name
                    image = cache_member(remote, root, filename, "images") if download else root / "images" / filename
                    txt = cache_member(remote, root, label, "labels") if download else root / "labels" / label
                    boxes = load_yolo(txt)
                    targets = remap([box for box in boxes if box[0] in NAMES], NAMES)
                    if {CLASS_NAMES[box[0]] for box in targets} != names or any(b[0] == 8 for b in boxes) != lemon:
                        raise ValueError(f"Манифест и рамки DFV16 расходятся для {filename}")
                    output.append(Frame(image, targets, "dfv16", "CC BY 4.0", "train",
                                        RECORD, AUTHOR, negative_kind="lemon" if lemon else ""))
        return output

    workers = 2 if download else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = [frame for result in pool.map(batch, [selected[i::workers] for i in range(workers)])
                  for frame in result]
    return sorted(frames, key=lambda frame: frame.image.name)


def load_dfv16(raw: Path, limit: int, per_class: int, seed: int, download: bool,
               cached_only: bool = False) -> list[Frame]:
    root = raw / "dfv16"
    docs = root / "documentation.zip"
    if download:
        fetch(DOC_ZIP, docs)
    selected = select(docs, limit, per_class, seed)
    if cached_only:
        selected = [item for item in selected if (root / "images" / item[0]).is_file()
                    and (root / "labels" / Path(item[0]).with_suffix(".txt")).is_file()]
    return convert(root, selected, download and not cached_only)

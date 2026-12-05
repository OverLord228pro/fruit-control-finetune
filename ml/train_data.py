"""Пишет YAML и списки кадров Ultralytics для каждого этапа обучения.
Контрольная выборка для выбора весов берётся только из публичного train.
"""

import random
from collections import defaultdict, deque
from pathlib import Path

import yaml

from ml.data_manifest import read_rows
from ml.data_records import CLASS_NAMES


def partitions(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["classes"]].append(row)
    control, train = [], []
    rng = random.Random(seed)
    for group in groups.values():
        group = sorted(group, key=lambda row: row["file"])
        rng.shuffle(group)
        split = max(1, round(len(group) * 0.1)) if len(group) >= 5 else 0
        control.extend(group[:split])
        train.extend(group[split:])
    if not control or not train:
        raise ValueError("Слишком мало публичных кадров для контрольной части")
    return train, control


def balanced_sample(rows: list[dict], limit: int, seed: int) -> list[dict]:
    items = sorted(rows, key=lambda row: row["file"])
    random.Random(seed).shuffle(items)
    groups = defaultdict(deque)
    for row in items:
        groups[row["classes"]].append(row)
    result = []
    while groups and len(result) < limit:
        for key in list(groups):
            group = groups[key]
            result.append(group.popleft())
            if not group:
                del groups[key]
            if len(result) == limit:
                break
    return result


def pack_lists(data: Path, rows: list[dict], folder: Path, kind: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{kind}.txt"
    paths = [(data / row["file"]).resolve() for row in rows]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError(f"Файлы для {kind} отсутствуют")
    file.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    return file.resolve()


def training_yaml(
    data: Path, output: Path, stage: int, limit: int, replay: float, seed: int,
    control_data: Path | None = None,
) -> Path:
    rows = read_rows(data)
    if any(row["subset"] != "train" and not row["file"].startswith("val_sets/") for row in rows):
        raise ValueError("Сначала соберите итоговую валидацию через ml.build_val")
    public = [row for row in rows if row["subset"] == "train" and row["source"] != "own"]
    control_rows = public if control_data is None else [
        row for row in read_rows(control_data) if row["subset"] == "train" and row["source"] != "own"
    ]
    train, control = partitions(control_rows, seed)
    control_ids = {row["file"] for row in control}
    if not control_ids <= {row["file"] for row in public}:
        raise ValueError("Контрольные кадры отсутствуют в расширенной сборке")
    if control_data is not None:
        train = [row for row in public if row["file"] not in control_ids]
    if stage == 2:
        own = [row for row in rows if row["subset"] == "train" and row["source"] == "own"]
        if not own:
            raise ValueError("Для этапа 2 нужны размеченные кадры собственной съёмки")
        public_replay = balanced_sample(train, round(len(own) * replay), seed)
        train = own + public_replay
    if limit:
        train = balanced_sample(train, limit, seed)
    names = {name for row in train for name in row["classes"].split("+") if name}
    if names != set(CLASS_NAMES):
        raise ValueError(f"В train должны быть четыре класса, найдены {sorted(names)}")
    output.mkdir(parents=True, exist_ok=True)
    params = {"path": str(data.resolve()), "train": str(pack_lists(data, train, output, "train")),
              "val": str(pack_lists(data, control, output, "control")), "names": list(CLASS_NAMES)}
    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    print(f"Train: {len(train)}, внутренняя контрольная часть: {len(control)}")
    return yaml_path

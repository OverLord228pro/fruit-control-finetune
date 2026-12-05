"""Проверяет минимумы, рамки, освещение и пересечения train/val.
Печатает таблицу и сохраняет Markdown-отчёт.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ml.build_val import overlaps
from ml.data_dedup import photo_hashes
from ml.data_manifest import VAL_SETS, class_counts, label_for, read_rows
from ml.data_records import CLASS_NAMES, IMAGE_EXTS
from ml.prepare_finetune import citrus_negative


def inspect(data: Path, rows: list[dict]) -> tuple[list[tuple], list[str]]:
    checks = []

    def add(requirement: str, minimum: str, actual, passed: bool) -> None:
        checks.append((requirement, minimum, actual, "PASS" if passed else "FAIL"))

    def counts(name: str, frames: list[dict], limits: tuple[int, int, int]) -> None:
        total, empty, boxes = limits
        empty_count = sum(not int(row["boxes"]) for row in frames)
        add(f"{name}, фото", str(total), len(frames), len(frames) >= total)
        add(f"{name}, пустые фото", str(empty), empty_count, empty_count >= empty)
        for label, amount in zip(CLASS_NAMES, class_counts(data, frames)):
            add(f"{name}, рамки {label}", str(boxes), amount, amount >= boxes)

    missing = [row["file"] for row in rows if not (data / row["file"]).is_file()
               or not label_for(data / row["file"]).is_file()]
    add("Кадры без пары фото/TXT", "0", len(missing), not missing)
    available = [row for row in rows if row["file"] not in missing]
    own = [row for row in available if row["source"] == "own"]
    train = [row for row in available if row["subset"] == "train"]
    own_train = [row for row in own if row["subset"] == "train"]
    own_val = [row for row in own if row["subset"] == "val_own"]
    val = [row for row in available if row["subset"] in VAL_SETS]
    hard = [row for row in available if row["subset"] == "val_hard"]
    primary = [row for row in val if row["subset"] == "val_oi"]
    counts("Собственная съёмка", own, (200, 40, 60))
    positives = sum(bool(int(row["boxes"])) for row in own)
    add("Собственная съёмка, фото с фруктами", "160", positives, positives >= 160)
    counts("Own train", own_train, (150, 30, 40))
    counts("Own val", own_val, (50, 10, 15))
    counts("Open Images validation, основная часть", primary, (150, 0, 50))
    counts("Объединённый val", val, (150, 0, 50))
    ratio = sum(not int(row["boxes"]) for row in val) / len(val) if val else 0
    add("Объединённый val, размер", "150–250", len(val), 150 <= len(val) <= 250)
    add("Объединённый val, доля пустых", "15–25%", f"{ratio:.1%}", 0.15 <= ratio <= 0.25)
    leaks = overlaps(data, train, val + hard) + overlaps(data, val, hard)
    train_scenes = {row["scene"] for row in own_train}
    val_scenes = {row["scene"] for row in own if row["subset"] != "train"}
    scene_leaks = train_scenes & val_scenes
    add("Пересечения train/val по путям, ID и pHash", "0", len(leaks), not leaks)
    citrus = sum(citrus_negative(row) for row in train if row["source"] != "own")
    oranges = sum("orange" in row["classes"].split("+") for row in train)
    add("Публичные негативы с цитрусами / кадры с orange в train", "≤ 1",
        f"{citrus}/{oranges}", citrus <= oranges)
    add("Пересечения собственных сцен", "0", len(scene_leaks), not scene_leaks)
    lighting = Counter(row["lighting"] or "не указано" for row in own)
    notes = ["Освещение собственных кадров — " + (", ".join(f"{key}: {value}"
                                                            for key, value in sorted(lighting.items())) or "нет данных")]
    own_raw = data / "own" / "images"
    neighbors = own
    if own_raw.is_dir():
        neighbors = [{"file": photo.relative_to(data).as_posix(), "scene": photo.stem.rsplit("_", 1)[0]}
                     for photo in own_raw.iterdir()
                     if photo.is_file() and photo.suffix.lower() in IMAGE_EXTS]
    notes.extend(neighbor_notes(data, neighbors))
    notes.extend(f"Нет пары фото/TXT — {file}" for file in missing[:15])
    notes.extend(f"Пересечение — {a}, {b}" for a, b in leaks[:15])
    for subset, amount in sorted(Counter(row["subset"] for row in val).items()):
        notes.append(f"{subset} — {amount} фото")
    return checks, notes


def neighbor_notes(data: Path, own: list[dict]) -> list[str]:
    scenes = defaultdict(list)
    for row in own:
        scenes[row["scene"]].append(data / row["file"])
    notes = []
    for scene, photos in scenes.items():
        previous = None
        for path in sorted(photos):
            signature = photo_hashes(path)[0]
            if previous and (signature ^ previous[1]).bit_count() <= 8:
                notes.append(f"Почти одинаковые кадры сцены {scene}: {previous[0].name} и {path.name}")
            previous = path, signature
    return notes


def report(data: Path, output: Path, manifest: str = "data_manifest.csv") -> bool:
    checks, notes = inspect(data, read_rows(data, manifest))
    lines = ["# Проверка данных", "", "| Требование | Минимум | Факт | Статус |",
             "|---|---:|---:|---|"]
    lines.extend("| " + " | ".join(map(str, check)) + " |" for check in checks)
    lines += [""] + [f"- {note}" for note in notes]
    text = "\n".join(lines) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text)
    return all(check[-1] == "PASS" for check in checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", default="data_manifest.csv")
    parser.add_argument("--report", type=Path, default=Path("docs/data_report.md"))
    args = parser.parse_args()
    raise SystemExit(0 if report(args.data_dir, args.report, args.manifest) else 1)

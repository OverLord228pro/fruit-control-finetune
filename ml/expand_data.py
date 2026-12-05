"""Добавляет DFV16 и Pear640 к публичному train, сохраняя исходный val.
Записывает расширенную сборку отдельно от базового эксперимента.
"""

import argparse
import shutil
from pathlib import Path

from ml.data_dedup import deduplicate
from ml.data_manifest import label_for, read_rows
from ml.data_output import DEDUP, MANIFEST, add_frame, csv_write, relative
from ml.data_records import Frame
from ml.dfv_source import load_dfv16
from ml.pear640_source import load_pear640


def copy_pairs(data: Path, output: Path, rows: list[dict]) -> None:
    for row in rows:
        source, target = data / row["file"], output / row["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        label_for(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        shutil.copyfile(label_for(source), label_for(target))


def expand(data: Path, output: Path, limit: int, seed: int, download: bool) -> None:
    if data.resolve() == output.resolve():
        raise ValueError("Для расширенной сборки нужна отдельная папка")
    base = read_rows(data)
    if not any(row["file"].startswith("val_sets/") for row in base):
        raise ValueError("Сначала соберите базовую валидацию")
    original = [Frame(data / row["file"], [], row["source"], row["license"], row["subset"]) for row in base]
    raw = data / "public" / "raw"
    extra = load_dfv16(raw, limit, 250, seed, download) + load_pear640(raw, seed, download)
    kept, log = deduplicate(original + extra)
    incoming = {frame.image for frame in extra}
    fresh = [frame for frame in kept if frame.image in incoming]
    if not fresh:
        raise ValueError("Ни один новый кадр не прошёл проверку дублей")
    copy_pairs(data, output, base)
    new = [add_frame(output, output / "merged" / frame.source, frame) for frame in fresh]
    for row, frame in zip(new, fresh):
        row["original_file"] = relative(frame.image, data)
    log = [{key: relative(value, data) if isinstance(value, Path) else value for key, value in row.items()}
           for row in log if row["file"] in incoming]
    csv_write(output / "manifests" / "data_manifest.csv", MANIFEST, base + new)
    previous = read_rows(data, "dedup_log.csv")
    csv_write(output / "manifests" / "dedup_log.csv", DEDUP, previous + log)
    for source in ("dfv16", "pear640"):
        print(f"{source}: принято {sum(frame.source == source for frame in fresh)} из "
              f"{sum(frame.source == source for frame in extra)} кандидатов")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/expanded"))
    parser.add_argument("--limit", type=int, default=180, help="лимит кадров DFV16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Лимит должен быть положительным")
    expand(args.data_dir, args.output, args.limit, args.seed, args.download)

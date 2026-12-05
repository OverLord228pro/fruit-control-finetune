"""Скачивает и готовит публичный train и кандидатов для val.
Запуск из корня: python -m ml.prepare_data --download
"""

import argparse
import random
from collections import Counter
from pathlib import Path

from ml.data_dedup import deduplicate
from ml.data_output import limited, save_prepared
from ml.lvis_source import load_lvis, make_review
from ml.open_images_source import load_oi
from ml.public_sources import load_fruitdet, load_lakshay, load_mbkinaci, load_roboflow

DEFAULT = ("oi-val", "oi-pear", "oi-train", "mbkinaci", "lakshay")
OPTIONAL = ("fruitdet", "roboflow", "lvis")


def collect(args: argparse.Namespace) -> list:
    raw = args.data_dir / "public" / "raw"
    download = args.download
    sources = {
        "oi-train": lambda: load_oi(raw, "train", args.per_class, 150, args.seed, download),
        "oi-val": lambda: load_oi(raw, "validation", 125, 85, args.seed, download),
        "oi-pear": lambda: load_oi(raw, "test", 32, 0, args.seed, download),
        "mbkinaci": lambda: load_mbkinaci(raw, download),
        "lakshay": lambda: load_lakshay(raw, download),
        "fruitdet": lambda: load_fruitdet(raw),
        "roboflow": lambda: load_roboflow(raw, download),
        "lvis": lambda: load_lvis(raw, download),
    }
    frames = []
    for name in args.sources:
        batch = sources[name]()
        if not batch:
            raise ValueError(f"{name}: нет пригодных кадров")
        print(f"{name}: {len(batch)} кандидатов", flush=True)
        frames.extend(batch)
    random.Random(args.seed).shuffle(frames)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="скачивать отсутствующие исходники")
    parser.add_argument("--sources", nargs="+", choices=DEFAULT + OPTIONAL, default=DEFAULT)
    parser.add_argument("--per-class", type=int, default=250, help="кадров train на источник и класс")
    parser.add_argument("--max-train", type=int, default=1600, help="общий лимит публичного train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lvis-review", action="store_true", help="выгрузить список LVIS для просмотра")
    args = parser.parse_args()
    if args.per_class < 1 or args.max_train < 1:
        parser.error("Лимиты должны быть положительными")
    try:
        if args.lvis_review:
            print(make_review(args.data_dir / "public" / "raw", args.per_class, args.seed))
            return
        frames = collect(args)
        clean, removed = deduplicate(frames)
        rows = save_prepared(args.data_dir, limited(clean, args.per_class, args.max_train), removed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Подготовка остановлена: {error}\n")
    for (subset, source), count in sorted(Counter((row["subset"], row["source"]) for row in rows).items()):
        print(f"{subset} / {source}: {count}")
    print(f"Дубликатов исключено: {len(removed)}")
    print(args.data_dir / "manifests" / "data_manifest.csv")


if __name__ == "__main__":
    main()

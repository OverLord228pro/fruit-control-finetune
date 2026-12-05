"""Добавляет к тренировочному пулу ещё несколько размеченных источников."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ml.data_manifest import read_rows
from ml.data_output import DEDUP, csv_write
from ml.dfv_source import load_dfv16
from ml.extra_sources import hf_fruits, lvis_coco, orchard_apples, packeat_reviewed, pear640
from ml.prepare_finetune import FIELDS, assemble, manifest_stats


def candidates(raw, args, old):
    frames = [] if any(row["source"] == "pear640" for row in old) else pear640(raw, args.seed, args.download)
    if args.lvis_zip:
        excluded = set(args.lvis_excluded.read_text(encoding="utf-8").split()) if args.lvis_excluded else set()
        frames += lvis_coco(raw, args.lvis_zip, args.seed, args.download, excluded)
    if args.hf_revision:
        frames += hf_fruits(raw, args.hf_revision)
    if args.dfv_limit:
        frames += load_dfv16(raw, args.dfv_limit, 400, args.seed, args.download, args.dfv_cache_only)
    if args.orchard_limit:
        frames += orchard_apples(raw, args.orchard_limit, args.seed, args.download)
    if args.packeat_review:
        frames += packeat_reviewed(raw, args.packeat_review)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--lvis-zip", type=Path)
    parser.add_argument("--lvis-excluded", type=Path, help="Имена кадров, пропущенных при ручном просмотре")
    parser.add_argument("--dfv-limit", type=int, default=0)
    parser.add_argument("--dfv-cache-only", action="store_true", help="взять уже скачанные пары DFV16")
    parser.add_argument("--hf-revision")
    parser.add_argument("--orchard-limit", type=int, default=0)
    parser.add_argument("--packeat-review", type=Path)
    parser.add_argument("--base-manifest", default="data_manifest.csv")
    parser.add_argument("--output-name", default="supplemental", choices=("supplemental", "retail"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    old = read_rows(data, args.base_manifest)
    extra = candidates(data / "public/raw", args, old)
    print(f"Кандидаты: {dict(Counter(frame.source for frame in extra))}", flush=True)
    rows, log = assemble(data, old, extra, [])
    manifests = data / "manifests"
    name = args.output_name
    csv_write(manifests / f"{name}_manifest.csv", FIELDS, rows)
    csv_write(manifests / f"{name}_dedup.csv", DEDUP, log)
    stats = manifest_stats(data, rows)
    (manifests / f"{name}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

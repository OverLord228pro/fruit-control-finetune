"""Фиксирует проверенную модель и параметры для воспроизводимого прогона."""

import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from backend.app.detector import ROOT, load_model, settings
from ml.data_manifest import read_rows
from ml.data_records import CLASS_NAMES
from ml.predict_folder import file_sha256


def freeze(weights, output, purpose):
    load_model(weights)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    state = {
        "date": datetime.now(timezone(timedelta(hours=3))).isoformat(timespec="seconds"),
        "commit": commit,
        "purpose": purpose,
        "weights": weights.resolve().relative_to(ROOT).as_posix(),
        "weights_sha256": file_sha256(weights),
        "config_path": "backend/app/config.json",
        "config": settings().model_dump(),
        "classes": list(CLASS_NAMES),
        "versions": {name: version(name) for name in ("torch", "torchvision", "ultralytics", "Pillow", "fastapi")},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/freeze.json")
    parser.add_argument("--purpose", choices=("public_demo", "organizers"), required=True)
    parser.add_argument("--data-dir", type=Path, help="данные собственной проверки для официальной заморозки")
    args = parser.parse_args()
    if args.purpose == "organizers":
        if args.data_dir is None:
            parser.error("Укажите датасет с собственной проверкой через --data-dir")
        own = [row for row in read_rows(args.data_dir) if row["source"] == "own" and row["subset"] == "val_own"]
        if len(own) < 50:
            parser.error("Официальная заморозка требует минимум 50 фото собственной проверочной части")
    state = freeze(args.weights, args.output, args.purpose)
    print(f"SHA-256 весов {state['weights_sha256']}")


if __name__ == "__main__":
    main()

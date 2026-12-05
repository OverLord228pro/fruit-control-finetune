"""Формирует CSV и JSON для сохранённых сцен.
В CSV по каждому фрукту есть три колонки: ожидалось, найдено, статус.
"""

import csv
from io import StringIO

from pydantic import TypeAdapter

from backend.app.schemas import Scene
from ml.data_records import CLASS_NAMES

COLUMNS = ["id", "created_at", "image_url", "model", "note"] + [
    f"{fruit}_{field}" for fruit in CLASS_NAMES for field in ("expected", "found", "status")
]


def csv_note(note: str) -> str:
    if note.lstrip().startswith(("=", "+", "-", "@")) or note.startswith(("\t", "\r", "\n")):
        return "'" + note
    return note


def to_csv(scenes: list[Scene]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS)
    writer.writeheader()
    for scene in scenes:
        row = dict(id=scene.id, created_at=scene.created_at.isoformat(), image_url=scene.image_url,
                   model=scene.model, note=csv_note(scene.note))
        for item in scene.comparison:
            prefix = item.class_name
            row[f"{prefix}_expected"] = item.expected
            row[f"{prefix}_found"] = item.found
            row[f"{prefix}_status"] = item.status
        writer.writerow(row)
    return buffer.getvalue()


def to_json(scenes: list[Scene]) -> bytes:
    return TypeAdapter(list[Scene]).dump_json(scenes, indent=2)

"""Хранит результаты приёмки в SQLite и JPEG/PNG в storage/images.
Каждая операция открывает и закрывает своё соединение.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.app.compare import compare
from backend.app.schemas import Counts, Detection, Scene, SceneSummary

DEFAULT_STORAGE = Path(__file__).resolve().parents[2] / "storage"


def storage_path() -> Path:
    return Path(os.environ.get("FRUIT_STORAGE", DEFAULT_STORAGE))


@contextmanager
def connection():
    directory = storage_path()
    directory.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(directory / "scenes.sqlite3")
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS scenes (
                id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, image TEXT NOT NULL,
                detection TEXT NOT NULL, expected TEXT NOT NULL, note TEXT NOT NULL
            )""")
            yield conn
    finally:
        conn.close()


def save(content: bytes, extension: str, detection: Detection, expected: Counts, note: str) -> int:
    if extension not in {".jpg", ".png"}:
        raise ValueError("Неизвестный формат фото")
    directory = storage_path() / "images"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}{extension}"
    with path.open("xb") as file:
        try:
            file.write(content)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    try:
        with connection() as conn:
            result = conn.execute(
                "INSERT INTO scenes (created_at, image, detection, expected, note) VALUES (?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), path.name, detection.model_dump_json(),
                 expected.model_dump_json(), note),
            )
        return result.lastrowid
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _scene(row: sqlite3.Row) -> Scene:
    detection = Detection.model_validate_json(row["detection"])
    expected = Counts.model_validate_json(row["expected"])
    return Scene(id=row["id"], created_at=row["created_at"], expected=expected,
                 counts=detection.counts, note=row["note"], model=detection.model,
                 image_url=f'/api/scenes/{row["id"]}/image', detection=detection,
                 comparison=compare(expected, detection))


def list_scenes(ids: list[int] | None = None) -> list[Scene]:
    query = "SELECT * FROM scenes"
    if ids is not None:
        query += " WHERE id IN (" + ",".join("?" for _ in ids) + ")"
    query += " ORDER BY id DESC"
    with connection() as conn:
        return [_scene(row) for row in conn.execute(query, ids or [])]


def summaries() -> list[SceneSummary]:
    return [SceneSummary.model_validate(scene, from_attributes=True) for scene in list_scenes()]


def get(scene_id: int) -> Scene | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
        return _scene(row) if row else None


def image_path(scene_id: int) -> Path | None:
    with connection() as conn:
        row = conn.execute("SELECT image FROM scenes WHERE id = ?", (scene_id,)).fetchone()
    return storage_path() / "images" / row["image"] if row else None

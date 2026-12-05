"""Проверяет сохранение в SQLite, чтение из нового соединения и экспорт.
PNG остаётся доступен по пути из записи истории.
"""

import csv
import json
from io import StringIO

from backend.app import db
from backend.app.export import COLUMNS, to_csv, to_json
from backend.app.schemas import Counts


def test_sqlite_and_exports(tmp_path, monkeypatch, photo, detection):
    monkeypatch.setenv("FRUIT_STORAGE", str(tmp_path))
    result = db.save(photo, ".png", detection, Counts(apple=1, pear=2), "=1+1")
    scene = db.get(result)
    assert scene.detection == detection
    assert db.image_path(result).read_bytes() == photo
    assert db.get(999) is None
    assert len(db.summaries()) == 1
    reader = csv.DictReader(StringIO(to_csv([scene])))
    assert reader.fieldnames == COLUMNS
    row = next(reader)
    assert row["note"] == "'=1+1"
    assert row["pear_expected"] == "2"
    assert row["apple_found"] == "1"
    payload = json.loads(to_json([scene]))[0]
    assert payload["note"] == "=1+1"
    assert payload["detection"]["boxes"][1]["uncertain"] is True

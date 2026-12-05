"""Создаёт FastAPI и маршруты распознавания, истории и экспорта.
Детектор, сверка и хранилище вынесены в отдельные модули.
"""

import re
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ValidationError

from backend.app import db, export
from backend.app.compare import compare
from backend.app.detector import detector
from backend.app.parser import parse_invoice
from backend.app.photo import read_photo
from backend.app.schemas import Comparison, Counts, Detection, Scene, SceneSummary

app = FastAPI(title="Фруктовый контроль")


class Invoice(BaseModel):
    text: str


class Review(BaseModel):
    expected: Counts
    detection: Detection


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/parse")
def parse(payload: Invoice) -> Counts:
    try:
        return parse_invoice(payload.text)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/compare")
def review(payload: Review) -> list[Comparison]:
    return compare(payload.expected, payload.detection)


@app.post("/api/detect")
def detect(image: Annotated[UploadFile, File()]) -> Detection:
    _, photo, _ = read_photo(image)
    try:
        return detector.detect(photo)
    except FileNotFoundError as error:
        raise HTTPException(503, str(error)) from error


@app.post("/api/scenes", status_code=201)
def create_scene(
    image: Annotated[UploadFile, File()],
    result: Annotated[str, Form()],
    expected: Annotated[str, Form()],
    note: Annotated[str, Form(max_length=1000)] = "",
) -> dict[str, int]:
    content, photo, extension = read_photo(image)
    try:
        detection = Detection.model_validate_json(result)
        invoice = Counts.model_validate_json(expected)
    except ValidationError as error:
        raise HTTPException(422, "Проверьте JSON результата и ожидаемых количеств") from error
    if (detection.width, detection.height) != photo.size:
        raise HTTPException(422, "Размер фото отличается от обработанного снимка")
    return {"id": db.save(content, extension, detection, invoice, note.strip())}


@app.get("/api/scenes")
def scenes() -> list[SceneSummary]:
    return db.summaries()


@app.get("/api/scenes/{scene_id}")
def scene(scene_id: int) -> Scene:
    result = db.get(scene_id)
    if result is None:
        raise HTTPException(404, "Сцена не найдена")
    return result


@app.get("/api/scenes/{scene_id}/image")
def scene_image(scene_id: int) -> FileResponse:
    path = db.image_path(scene_id)
    if path is None or not path.is_file():
        raise HTTPException(404, "Фото сцены не найдено")
    return FileResponse(path)


@app.get("/api/export")
def export_history(format: Literal["csv", "json"] = "csv", ids: str | None = None) -> Response:
    requested = None
    if ids is not None:
        if not re.fullmatch(r"[1-9][0-9]{0,17}(?:,[1-9][0-9]{0,17})*", ids):
            raise HTTPException(422, "Передайте ids в виде 1,2,3")
        requested = list(dict.fromkeys(map(int, ids.split(","))))
    records = db.list_scenes(requested)
    if requested is not None and len(records) != len(requested):
        raise HTTPException(404, "Одна из сцен не найдена")
    body = "\ufeff" + export.to_csv(records) if format == "csv" else export.to_json(records)
    return Response(body, media_type="text/csv" if format == "csv" else "application/json",
                    headers={"Content-Disposition": f'attachment; filename="scenes.{format}"'})

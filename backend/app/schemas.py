"""Описывает данные рамок, накладной, сверки и сохранённой сцены.
Проверяет соответствие id класса и согласованность рабочих счётчиков.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml.data_records import CLASS_NAMES

Fruit = Literal["apple", "banana", "pear", "orange"]
Count = Annotated[int, Field(strict=True, ge=0)]
Pixel = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Counts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    apple: Count = 0
    banana: Count = 0
    pear: Count = 0
    orange: Count = 0


class Box(BaseModel):
    class_id: Annotated[int, Field(ge=0, le=3)]
    class_name: Fruit
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    box: tuple[Pixel, Pixel, Pixel, Pixel]
    uncertain: bool

    @model_validator(mode="after")
    def check_box(self):
        if CLASS_NAMES[self.class_id] != self.class_name:
            raise ValueError("ID и имя класса не совпадают")
        x1, y1, x2, y2 = self.box
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Рамка должна иметь ненулевую площадь")
        return self


def work_counts(boxes: list[Box]) -> Counts:
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for box in boxes:
        if not box.uncertain:
            counts[box.class_name] += 1
    return Counts(**counts)


class Detection(BaseModel):
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    boxes: list[Box]
    counts: Counts
    model: str = "best"

    @model_validator(mode="after")
    def check_counts(self):
        if self.counts != work_counts(self.boxes):
            raise ValueError("Счётчики не совпадают с рабочими рамками")
        if any(box.box[2] > self.width or box.box[3] > self.height for box in self.boxes):
            raise ValueError("Рамка выходит за границы фото")
        return self


class Comparison(BaseModel):
    class_name: Fruit
    expected: Count
    found: Count
    status: str
    uncertain: Count


class SceneSummary(BaseModel):
    id: int
    created_at: datetime
    expected: Counts
    counts: Counts
    note: str
    model: str
    image_url: str


class Scene(SceneSummary):
    detection: Detection
    comparison: list[Comparison]

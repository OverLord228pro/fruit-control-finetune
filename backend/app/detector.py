"""Загружает четырёхклассовые веса по первому запросу.
Делит предсказания на рабочие и сомнительные по порогам config.json.
"""

import json
import os
from pathlib import Path
from threading import Lock

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from backend.app.schemas import Box, Detection, work_counts
from ml.data_records import CLASS_NAMES
from ml.inference import device_name

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")


class Settings(BaseModel):
    conf_low: float = Field(ge=0, le=1)
    conf_work: float = Field(ge=0, le=1)
    imgsz: int = Field(default=416, ge=32)

    @model_validator(mode="after")
    def thresholds(self):
        if self.conf_low > self.conf_work:
            raise ValueError("conf_low должен быть не выше conf_work")
        return self


def settings() -> Settings:
    return Settings(**json.loads(CONFIG.read_text(encoding="utf-8")))


def weights_path() -> Path:
    if custom := os.environ.get("FRUIT_WEIGHTS"):
        return Path(custom)
    path = ROOT / "weights" / "best.pt"
    stage1 = path.with_name("stage1.pt")
    return stage1 if not path.is_file() and stage1.is_file() else path


def load_model(path: Path):
    from ultralytics import YOLO

    if not path.is_file():
        raise FileNotFoundError("Не найдены веса. Путь загрузки указан в README")
    model = YOLO(str(path))
    if model.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("Веса должны содержать четыре класса проекта с фиксированными ID")
    return model


class Detector:
    def __init__(self):
        self.lock = Lock()
        self.path = None
        self.model = None

    def detect(self, image: Image.Image) -> Detection:
        cfg = settings()
        path = weights_path()
        with self.lock:
            if self.model is None or self.path != path:
                self.model = load_model(path)
                self.path = path
            result = self.model.predict(image, conf=max(0.0, cfg.conf_low - 1e-6),
                                        imgsz=cfg.imgsz, device=device_name(), verbose=False)[0]
            raw_boxes = result.boxes.data.cpu().tolist()
        boxes = []
        for x1, y1, x2, y2, confidence, class_id in raw_boxes:
            if confidence < cfg.conf_low or x1 >= x2 or y1 >= y2:
                continue
            boxes.append(Box(class_id=int(class_id), class_name=CLASS_NAMES[int(class_id)],
                             confidence=confidence, box=(x1, y1, x2, y2),
                             uncertain=confidence < cfg.conf_work))
        return Detection(width=image.width, height=image.height, boxes=boxes,
                         counts=work_counts(boxes), model=path.stem)


detector = Detector()

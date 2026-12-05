"""Считает IoU, Precision/Recall/F1 и AP по рамкам.
Совпадения ищутся по кадру и классу, каждая ручная рамка используется один раз.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

XYXY = tuple[float, float, float, float]


@dataclass
class Observation:
    subset: str
    negative_kind: str
    truth: list[tuple[int, XYXY]]
    predicted: list[tuple[int, float, XYXY]]
    milliseconds: float = 0


def iou(a: XYXY, b: XYXY) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def matches(frames: list[Observation], cls: int, threshold: float) -> tuple[int, list[tuple[float, bool]]]:
    targets = defaultdict(list)
    predictions = []
    for index, frame in enumerate(frames):
        targets[index].extend(box for kind, box in frame.truth if kind == cls)
        predictions.extend((score, index, box) for kind, score, box in frame.predicted if kind == cls)
    count = sum(map(len, targets.values()))
    result = []
    for score, index, box in sorted(predictions, key=lambda row: -row[0]):
        available = targets[index]
        options = [(iou(box, target), k) for k, target in enumerate(available)]
        best, key = max(options, default=(0.0, -1))
        if best >= threshold and key >= 0:
            available.pop(key)
        result.append((score, best >= threshold and key >= 0))
    return count, result


def average_precision(total: int, hits: list[tuple[float, bool]]) -> float | None:
    if total == 0:
        return None
    curve = [(0.0, 0.0)]
    true = 0
    for rank, (_, success) in enumerate(hits, 1):
        true += success
        curve.append((true / total, true / rank))
    return sum(max((precision for recall, precision in curve if recall >= point / 100), default=0.0)
               for point in range(101)) / 101


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def count_errors(frames: list[Observation], confidence: float) -> list[list[int]]:
    errors = []
    for frame in frames:
        truth = Counter(cls for cls, _ in frame.truth)
        found = Counter(cls for cls, score, _ in frame.predicted if score >= confidence)
        errors.append([abs(truth[cls] - found[cls]) for cls in range(4)])
    return errors
